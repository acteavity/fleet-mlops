"""One logger for the whole project: console + logs/pipeline.log."""
import logging

from fleet.config import LOG_DIR


def get_logger(name="fleet"):
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(LOG_DIR / "pipeline.log")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except OSError:
        logger.warning("could not open logs/pipeline.log; logging to console only")
    logger.propagate = False
    return logger
