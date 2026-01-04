import logging
import os
import re
from typing import Optional

from rich.logging import RichHandler


class Logger:
    def __init__(
        self, name: str = "dp_diffusion", path: Optional[str] = None, console_print: bool = True, level: Optional[int] = logging.DEBUG
    ):
        """
        Logger 모듈 생성자

        Args:
            name (str): Logger 이름
            path (str): Logging을 파일로 저장할 경우 경로
                - None: File handler 지정하지 않음(파일 저장X)
                - str: 해당 경로에 self.name.log 이름으로 log 파일 저장
            console_print (bool): Console에 출력할 지 여부
                - True: Console에 출력함 => Test mode에서만 사용해야 돼!
                - False: Console에 출력하지 않음 => File log에 사용
            level (Optional[int]): logging Level
        """
        self.__name = name
        self.__path = re.sub("/$", "", path) if isinstance(path, str) else path
        self.console_print = console_print
        self.__level = level
        self.__logger = self.__make_logger()

    @property
    def name(self):
        return self.__name

    @property
    def path(self):
        return self.__path

    @property
    def level(self):
        return self.__level

    @property
    def logger(self):
        return self.__logger

    def __make_logger(self) -> logging.Logger:
        """
        Logger 생성 함수

        Returns:
            logging.Logger: Logger 모듈
        """
        rich_formatter = "%(asctime)s %(funcName)s Line %(lineno)d [%(levelname)s]: %(message)s"

        if self.name in logging.Logger.manager.loggerDict:
            del logging.Logger.manager.loggerDict[self.name]

        logger = logging.getLogger(self.name)

        # Check handler exists
        if logger.hasHandlers():
            logger.handlers.clear()

        logger.setLevel(self.level)
        formatter = logging.Formatter(rich_formatter)

        ## Console Handler
        console = RichHandler(rich_tracebacks=True)
        console.setLevel(self.level if self.console_print is True else logging.ERROR)
        console.setFormatter(formatter)
        logger.addHandler(console)

        if self.path is not None:
            ## Make log directory
            os.makedirs(self.path, exist_ok=True)
            ## log file
            logpath = f"{self.path}/{self.name}.log"

            ## File Handler
            file_handler = logging.FileHandler(filename=logpath, mode="a", encoding="utf-8")
            file_handler.setLevel(self.level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

        return logger
