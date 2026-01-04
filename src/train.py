import datetime
import logging
import os
import sys
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yaml

current_path = os.path.dirname(__file__)
sys.path.append(current_path)

from data.data_factor import create_dataloaders
from data.data_loader import DataReader
from models.base_model import BaseModel
from models.hyperparameter_space import HYPEROPT_SPACE
from models.model_factory import get_model
from utils.logger import Logger
from utils.seed import set_random_seed


class TrainRunner:
    """
    Wrapper class that orchestrates loading data, training models, and evaluating results.

    This class:
        - Loads raw CSV data and performs scaling and splitting (train/val/test).
        - Initializes a specified forecasting model.
        - Fits the model using training and validation sets.
        - Evaluates the model on the test set using sliding-window predictions.
        - Saves metrics and prediction results to CSV.

    Attributes:
        config (Dict[str, Any]): Model and data configuration loaded from YAML.
        data_nm (str): Name of dataset being used.
        model_nm (str): Name of model specified in configuration.
        train_df (pd.DataFrame): Scaled training DataFrame.
        valid_df (pd.DataFrame): Scaled validation DataFrame.
        test_df (pd.DataFrame): Scaled test DataFrame.
        feature_nms (List[str]): Names of features included for training.
        target_nm (str): Name of the target column.
        save_dir (str): Directory where model and metric files will be saved.
        model_path (str): File path for saving the trained model weights.
        metrics_path (str): File path for saving the evaluation metrics.
    """

    def __init__(
        self,
        config_path: str,
        data_nm: str = "ETTh1",
        model_name: Optional[str] = None,
        is_univariate: Optional[bool] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        """
        Initialize TrainRunner by loading configuration, datasets, and preparing paths.

        Args:
            config_path: Path to the YAML file containing model and data configuration.
            data_nm: Name of the dataset (e.g., 'ETTh1').
            model_name: Optional override for the model name in config.
            is_univariate: If True, only the target column is used as input.
            logger: Optional logger instance for progress and debugging messages.
        """
        self.logger = logger or logging.getLogger(f"{__name__}__{data_nm}__{model_name}")
        self.data_nm = data_nm
        self.is_univariate = is_univariate
        self.logger.info("%s Trainer is Start", self.data_nm)

        # Load configuration and data index
        with open(config_path, "r") as f:
            self.config: Dict[str, Any] = yaml.safe_load(f)

        # Random seed
        self.seed: int = self.config["data"]["seed"]

        # Override model name if supplied
        if model_name:
            self.config["model"]["name"] = model_name
        self.model_nm: str = self.config["model"]["name"]
        self.logger.info("Set Model: %s", self.model_nm)

        ## Available univairate model: "NLinear", "DLinear", "PatchTST"
        if is_univariate is True:
            assert self.model_nm in ["NLinear", "DLinear", "PatchTST"], (
                f"{self.model_nm} cannot support univariate model"
            )

        # Load raw: unscaled dataframes
        self.raw_df = DataReader(
            root_path=os.path.join(current_path, "..", "dataset"),
            dataset_name=self.data_nm,
            date_col=self.config["data"]["date_nm"],
            target_col=self.config["data"]["target_nm"],
            features="S" if self.is_univariate else "M",
        ).load_raw()

        # Configure feature names: only target for univariate, else target + other features
        self.target_nm: str = self.config["data"]["target_nm"]
        self.date_nm: str = self.config["data"]["date_nm"]
        if self.is_univariate:
            self.feature_nms = [self.target_nm]
        else:
            other_features = sorted(list(set(self.raw_df.columns) - set([self.date_nm, self.target_nm])))
            self.feature_nms = [self.target_nm] + other_features

        # Set up result paths
        prefix_nm = (
            f"{self.model_nm.lower()}__univariate" if self.is_univariate else f"{self.model_nm.lower()}__multivariate"
        )
        self.save_dir = os.path.join(os.path.abspath(os.path.join(current_path, "..")), "result")
        self.model_path = os.path.join(self.save_dir, "model", f"{prefix_nm}__model.pth")
        self.metrics_path = os.path.join(self.save_dir, f"{prefix_nm}__prediction_metric.csv")

        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(os.path.join(self.save_dir, "model"), exist_ok=True)

        return None

    def _init_model(self) -> BaseModel:
        """
        Instantiate and return a model using the configuration.

        Returns:
            An initialized subclass of BaseModel configured with the correct parameters.
        """
        # Ensure reproducibility
        set_random_seed(self.seed)

        # Retrieve model class and parameters
        name = self.config["model"]["name"]
        params = self.config["model"]["params"][name]
        model = get_model(
            name=name,
            date_nm=self.config["data"]["date_nm"],
            target_nm=self.config["data"]["target_nm"],
            feature_nms=self.feature_nms,
            freq=self.config["data"].get("freq"),
            seed=self.seed,
            logger=self.logger,
            **params,
        )
        model.to(model.device)
        self.logger.debug("Initialized %s on %s", name, model.device)

        return model

    def _inverse_scale(self, vals: Sequence[float], scaler) -> List[float]:
        """
        Inverse transform a list of scaled values back to the original scale.

        Args:
            vals: Sequence of scaled values.
            scaler: Fitted sklearn scaler used for inverse transformation.

        Returns:
            List of values transformed back to the original scale.
        """
        return scaler.inverse_transform(np.array(vals).reshape(-1, 1)).flatten().tolist()

    def train(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Train the selected model and evaluate on the test set.

        Training uses the scaled training and validation DataFrames.
        Evaluation is performed on the scaled test DataFrame by computing sliding-window
        predictions and flattening them to compute overall MSE, MAE, and MAPE.

        Returns:
            A tuple consisting of:
            - DataFrame containing aggregated metrics (mse, mae, mape).
            - DataFrame containing prediction output (empty unless modified to collect predictions).
        """
        # Collect metric results
        prediction_metrics: List[Dict[str, Union[str, float]]] = []

        # Model parameter
        model_config = self.config["model"]["params"][self.model_nm]
        # fmt: off

        # Initialize and fit model
        model = self._init_model()
        wants_dict = model.requires_batch_dict
        self.logger.debug(f"DataLoader Type: {wants_dict}")

        # Data Set & Loader
        (
            (train_set, train_loader),
            (val_set, val_loader),
            (test_set, test_loader),
            (pred_set, pred_loader),
        ) = create_dataloaders(
            embed="timeF",
            train_only=False,
            batch_size=model_config["batch_size"],
            freq=self.config["data"].get("freq") or "h",
            data_type_list=["train", "val", "test", "pred"],
            seq_len=model_config["input_window"],
            label_len=model_config["output_window"],
            pred_len=model_config["output_window"],
            features="S" if self.is_univariate else "M",
            target=self.config["data"]["target_nm"],
            raw_df=self.raw_df,
            return_dict=wants_dict,
        )

        # Training model
        model.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            patience=self.config["train"]["patience"],
            is_early_stopping=self.config["train"]["is_early_stopping"],
            hyperopt_space=HYPEROPT_SPACE[self.model_nm] if self.config["train"]["is_optimize_hyperpara"] else None,
            max_evals=self.config["train"]["opt_max_evals"],
            opt_early_stop=self.config["train"]["opt_early_stop"],
            best_model_path=self.model_path,
        )
        # fmt: on

        # Calculate test score
        mse, mae, mape = model.evaluate_metric(
            pred_loader=test_loader,
            device=model.device,
            sample_n=None if self.model_nm != "TimeGrad" else 4,
            logger=self.logger,
            model_name=self.model_nm,
        )
        metric_dict = {"model_type": self.model_nm, "mse": mse, "mae": mae, "mape": mape}
        prediction_metrics.append(metric_dict)
        self.logger.debug(
            "%s__%s Metric: %s",
            self.data_nm,
            self.model_nm,
            {k: round(v, 4) for k, v in metric_dict.items() if k != "model_type"},
        )

        # Save metrics
        metric_df = pd.DataFrame(prediction_metrics)
        metric_df.to_csv(self.metrics_path, index=False)
        self.logger.info("Saved metrics: %s", self.metrics_path)

        # Prediction values
        prediction_df = pd.DataFrame()
        return metric_df, prediction_df

    def main(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Run the complete training and evaluation process.

        Returns:
            A tuple consisting of the metrics DataFrame and the prediction DataFrame.
        """
        start_time = datetime.datetime.now()

        ## Execute training model
        metric_df, prediction_df = self.train()

        self.logger.info("End of Training & Inference %s Model", self.model_nm.upper())
        self.logger.debug(
            "Training & Inference %s Model Elapsed time: %s",
            self.model_nm.upper(),
            datetime.datetime.now() - start_time,
        )

        return metric_df, prediction_df


# fmt: off
if __name__ == "__main__":
    ## Set name of Dataset
    DATASET_NM: str = "ETTh1"
    ## Set TSF Model name
    MODEL_NM: str = "TimeGrad"  # "NLinear", "DLinear", "PatchTST", "ITransformer", "TSMixer", "TimeGrad", "SSSD", ...

    ## Set Logger
    log_dir = os.path.join(os.path.abspath(os.path.join(current_path, "..")), "logs")
    os.makedirs(log_dir, exist_ok=True)
    logger = Logger(
        name=f"{DATASET_NM}_{MODEL_NM}_Trainer__{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}",
        path=log_dir,
        console_print=True,
        level=logging.DEBUG,
    ).logger

    ## Check Model name
    MODEL_NMS = [
        "NLinear", "DLinear", "PatchTST", "ITransformer", "TSMixer",  # Traditional model
        ## Diffusion-based model
        "TimeGrad",  # 구현 완료
        "SSSD",  # 구현 완료
        "CN-Diff ",  # TBD
        "TSDiff",  # TBD
        "Diffusion-TS",  # TBD
        "ARMD",  # TBD
    ]
    assert MODEL_NM in MODEL_NMS, logger.error(f"Model(:{MODEL_NM}) should be one of {MODEL_NMS}")

    ## Config file
    CONFIG_PATH = os.path.join(os.path.abspath(os.path.join(current_path, "..")), "config") + f"/settings_{DATASET_NM}.yaml"
    
    ## Define Trainer Module
    trainer = TrainRunner(
        config_path=CONFIG_PATH,
        data_nm=DATASET_NM,
        is_univariate=False,
        model_name=MODEL_NM,
        logger=logger,
    )
    ## Fitting and Calculate metrics
    trainer.main()

# fmt: on
