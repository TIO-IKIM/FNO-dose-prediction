import yaml
from pathlib import Path
from argparse import ArgumentParser
import logging
import os
import sys
import traceback
import datetime
import torch
import lightning.pytorch as pl
import lightning as L
import wandb
from lightning.pytorch.loggers import WandbLogger
import random
from torch.utils.data import DataLoader
from functions.dose_distribution_cut import Dose_distribution_dataset
import functions.training_functions as train_f
from model.general_model import ProtonPhysicsFNO
from torch.utils.data import Subset
from lightning.pytorch.callbacks import EarlyStopping

# general idea of file:
# execute the entire NO process
# settings are done with config.yaml file but can be overwritten with argparse
# logging is done 


SEED = 0

def main(args, run_id):
    non_RS =True
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    pl.seed_everything(SEED)

    # print program versions
    logger.info(f"Python version: {sys.version}")
    logger.info(f"PyTorch version: {torch.__version__}")
    logger.info(f"Lightning version: {pl.__version__}")  # type: ignore
    logger.info(f"CUDA version: {torch.version.cuda}")  # type: ignore
    logger.info(f"CUDNN version: {torch.backends.cudnn.version()}")
    logger.info(f"Wandb version: {wandb.__version__}")

    # torch precision settings medium, high or highest possible
    torch.set_float32_matmul_precision("high")

    # ensure that cut area is ok, given in mm
    if not(args.scale_invariant) and args.cut_area is None:
        cut_area = [96,96,336]
    else:
        cut_area = args.cut_area

    # load datasets for train and validation
    train_dataset = Dose_distribution_dataset(
        bucket_name= args.bucket_name,
        access_key = args.access_key,
        secret_key = args.secret_key,
        endpoint = args.endpoint,
        secure = args.secure,
        cal_prefix = args.cal_prefix,
        txt_prefix = args.txt_prefix,
        data_prefix= args.data_prefix,
        num_workers = args.num_workers_data_loading,
        prefix = args.prefix,
        partition= "train", 
        split_ratio=args.split_ratio,
        double_precision= args.double_precision,
        cut_area= cut_area,
        keep_data=args.keep_data,
        small_test=args.small_test,
        normalize_dose=args.normalize_dose,
        non_RS=non_RS
    )

    val_dataset = Dose_distribution_dataset(
        bucket_name= args.bucket_name,
        access_key = args.access_key,
        secret_key = args.secret_key,
        endpoint = args.endpoint,
        secure = args.secure,
        cal_prefix = args.cal_prefix,
        txt_prefix = args.txt_prefix,
        data_prefix= args.data_prefix,
        num_workers = args.num_workers_data_loading,
        prefix = args.prefix,
        partition= "val", 
        split_ratio=args.split_ratio,
        double_precision= args.double_precision,
        cut_area= cut_area,
        keep_data=args.keep_data,
        small_test=args.small_test, 
        normalize_dose=args.normalize_dose,
        non_RS = non_RS
    )

    # just for quick testing of code (2 beams for 2 patients only)
    if args.small_test:
        train_dataset = Subset(train_dataset, range(0, args.batch_size * 2))
        val_dataset   = Subset(val_dataset,   range(0, args.batch_size * 2))
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True, 
        drop_last=True,
        persistent_workers=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )

    # weight input as additional scalar input 
    if args.normalize_dose:
        scalar_dim = 6
    else:
        scalar_dim = 7

    # decide if radial map is used or not, if yes 3 channels are used, if not 2 channels are used
    if args.radial_map:
        input_channels = 3
    else:
        input_channels = 2

    model = ProtonPhysicsFNO(input_channels=input_channels, 
                            scalar_dims=scalar_dim, 
                            width=args.width, 
                            modes= args.NO_modes,
                            num_hybrid_layers=args.num_hybrid_layers,
                            num_FNO_layers = args.num_FNO_layers, 
                            drop_prob = args.drop_prob,
                            projector_width=args.projector_width,
                            learning_rate = args.learning_rate,
                            num_epochs=args.num_epochs,
                            radial_map = args.radial_map,  
                            film_hidden_dim = args.film_hidden_dim,
                            base_filters = args.base_filters
                            )

    # Init cloud logger (wandb)
    if args.no_logs:
        wandb_logger = WandbLogger(mode="disabled")
    else:
        wandb_logger = WandbLogger(
        entity=args.wandb_entity,
        project="NO_dose_prediction",
        name=args.name,
        id=run_id,
        tags=args.wandb_tags,
        config={
            "learning_rate": args.learning_rate,
            "architecture": "FNO",
            "dataset": "WPE-4 patients",
            "epochs": args.num_epochs,
        },
    )

    # init checkpoints for callbacks
    checkpoint_callback = pl.callbacks.ModelCheckpoint(  # type: ignore
        dirpath=(Path(args.checkpoint_path) / run_id),
        filename="{epoch}",
        save_top_k=-1,
        every_n_epochs=args.log_every_n_epochs,
        verbose=True,
    )

    # early_stop_callback = EarlyStopping(
    # monitor="val_loss",     # The name you used in self.log() in validation_step
    # patience=10,            # Number of validation checks with no improvement
    # verbose=True,
    # mode="min"              # We want to minimize the loss
    # )

    # init trainer
    trainer = L.Trainer(
        deterministic=False,
        accelerator=args.accelerator,
        num_nodes=args.num_nodes,
        strategy="auto",     # or "none"
        devices=1,           # run on one GPU/CPU only
        max_epochs=args.num_epochs,
        gradient_clip_val=0.5, 
        gradient_clip_algorithm="norm",
        logger=[
            wandb_logger,
        ],
        callbacks=[
            checkpoint_callback,
            # early_stop_callback,
        ],
        log_every_n_steps=5,
        accumulate_grad_batches=args.accumulated_grad_patches,
    )
    
    # start training or validation
    if args.mode == "train":
        trainer.fit(
            model=model,
            train_dataloaders=train_loader,  # type: ignore
            val_dataloaders=val_loader,
        )
    elif args.mode == "val":
        trainer.validate(
            model=model,
            dataloaders=val_loader,
        )
    else:
        raise ValueError("Invalid mode")
    


def build_args():
    pre_parser = ArgumentParser(add_help=False)
    # load config file as default
    pre_parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration YAML file."
    )

    temp_args, _ = pre_parser.parse_known_args()

    with open(temp_args.config, "r") as f:
        config = yaml.safe_load(f)

    parser = ArgumentParser(parents=[pre_parser])
    
    # start of real configurations
    parser.add_argument(
        "--num_workers",
        type=int,
        default=config["data_loading"]["num_workers"],
        help="how many workers are used during training",
    )

    parser.add_argument(
        "--bucket_name",
        type=str,
        default=config["data_loading"]["bucket_name"],
        help="bucket name for minio",
    )
    
    parser.add_argument(
        "--access_key",
        type=str,
        default=config["data_loading"]["access_key"],
        help="access key for minio",
    )

    parser.add_argument(
        "--secret_key",
        type=str,
        default=config["data_loading"]["secret_key"],
        help="secret key for minio",
    )

    parser.add_argument(
        "--endpoint",
        type=str,
        default=config["data_loading"]["endpoint"],
        help="endpoint for minio",
    )

    parser.add_argument(
        "--secure",
        type=bool,
        default=config["data_loading"]["secure"],
        help="secure modus in minio or not",
    )

    parser.add_argument(
        "--cal_prefix",
        type=str,
        default=config["data_loading"]["cal_prefix"],
        help="prefix with path to calibration curve of CT",
    )

    parser.add_argument(
        "--txt_prefix",
        type=str,
        default=config["data_loading"]["txt_prefix"],
        help="prefix with path to txt files where the calibration curve of a patient is saved",
    )

    parser.add_argument(
        "--data_prefix",
        type=str,
        default=config["data_loading"]["data_prefix"],
        help="prefix with path to general data files like beam parameters",
    )

    parser.add_argument(
        "--num_workers_data_loading",
        type=int,
        default=config["data_loading"]["num_workers_data_loading"],
        help="number of workers for data loading, maximum should be number of patients looked at",
    )

    parser.add_argument(
        "--prefix",
        type=str,
        default=config["data_loading"]["prefix"],
        help="<prefix path to general patients in minio folder structure",
    )

    parser.add_argument(
        "--num_nodes",
        type=int,
        default=config["data_loading"]["num_nodes"],
        help="number of nodes during training",
    )

    parser.add_argument(
        "--devices",
        type=int,
        default=config["data_loading"]["devices"],
        help="how many devices used for training",
    )

    parser.add_argument(
        "--augmentation",
        type=bool,
        default=config["data_loading"]["augmentation"],
        help="activate augmentation of flipping and changing pixel size",
    )

    parser.add_argument(
        "--keep_data",
        type=bool,
        default=config["data_loading"]["keep_data"],
        help="if possible keep data, which was extracted before",
    )

    parser.add_argument(
        "--name",
        type=str,
        default=config["hyperparameters"]["name"],
        help="Name of this training",
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices= ["train", "val"],
        default=config["hyperparameters"]["mode"],
        help="mode if training or validating",
    )

    parser.add_argument(
        "--split_ratio",
        type=list,
        default=config["hyperparameters"]["split_ratio"],
        help="ratio of training (first) and validation (second) data, test ratio is implicit given, later it is ensured that at least one patient is in every group",
    )

    parser.add_argument(
        "--num_epochs",
        type=int,
        default=config["hyperparameters"]["num_epochs"],
        help="number of maximum epochs",
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=config["hyperparameters"]["learning_rate"],
        help="learning rate of NO",
    )

    parser.add_argument(
        "--double_precision",
        type=bool,
        default=config["hyperparameters"]["double_precision"],
        help="precision of float values, for local this has to be False",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=config["hyperparameters"]["batch_size"],
        help="Batch size used",
    )

    parser.add_argument(
        "--accelerator",
        type=str,
        default=config["hyperparameters"]["accelerator"],
        help="cpu or gpu",
    )

    parser.add_argument(
        "--variable_input_size",
        type=bool,
        default=config["hyperparameters"]["variable_input_size"],
        help="use variable input size or not. if variable batches are lists, which are slower, but also gpu is ot limited anymore for high batch sizes",
    )
    
    parser.add_argument(
        "--accumulated_grad_patches",
        type=int,
        default=config["hyperparameters"]["accumulated_grad_patches"],
        help="number of batch size accumulated: total batch size is batch_size * accumulated_grad_patches",
    )

    parser.add_argument(
        "--base_filters",
        type=int,
        default=config["model_params"]["base_filters"],
        help="Base number of filters in the network",
    )

    parser.add_argument(
        "--cut_area",
        type=train_f.parse_cut_area, 
        default=config["model_params"]["cut_area"],
        help="List [x, y, z] in mm or None",
    )

    parser.add_argument(
        "--include_wet",
        type=bool,
        default=config["model_params"]["include_wet"],
        help="is a second channel added, which contains the went through stopping power, ",
    )

    parser.add_argument(
        "--include_scale",
        type=bool,
        default=config["model_params"]["include_scale"],
        help="3 more channels in ct which represent spatial location",
    )

    parser.add_argument(
        "--scalar_dims",
        type=int,
        default=config["model_params"]["scalar_dims"],
        help="how many scalars are used in film to predict beam shape",
    )

    parser.add_argument(
        "--width",
        type=int,
        default=config["model_params"]["width"],
        help="width of FNO and hybrid layers",
    )

    parser.add_argument(
        "--NO_modes",
        type=list,
        default=config["model_params"]["NO_modes"],
        help="modes used in FNO layer",
    )

    parser.add_argument(
        "--num_hybrid_layers",
        type=int,
        default=config["model_params"]["num_hybrid_layers"],
        help="number of hybrid layers",
    )

    parser.add_argument(
        "--num_FNO_layers",
        type=int,
        default=config["model_params"]["num_FNO_layers"],
        help="number of FNO layers",
    )

    parser.add_argument(
        "--drop_prob",
        type=float,
        default=config["model_params"]["drop_prob"],
        help="monte carlo drop probability",
    )

    parser.add_argument(
        "--projector_width",
        type=list,
        default=config["model_params"]["projector_width"],
        help="number of channels used in step in projector",
    )

    parser.add_argument(
        "--scale_invariant",
        type=list,
        default=config["model_params"]["scale_invariant"],
        help="is scale_invariant. if yes disco own code, input scale, cut area variable",
    )

    parser.add_argument(
        "--film_hidden_dim",
        type=int,
        default=config["model_params"]["film_hidden_dim"],
        help="hidden dimension for film layer in FNO",
    )

    parser.add_argument(
            "--radial_map",
            type=bool,
            default=config["model_params"]["radial_map"],
            help="use radial map in the model",
        )
    
    parser.add_argument(
        "--normalize_dose",
        type=bool,
        default=config["model_params"]["normalize_dose"],
        help="Is dose noramlized or not",
    )

    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=config["logger"]["checkpoint_path"],
        help="path for saved checkpoints",
    )

    parser.add_argument(
        "--log_path",
        type=str,
        default=config["logger"]["log_path"],
        help="path for saved logs",
    )

    parser.add_argument(
        "--no_logs",
        type=bool,
        default=config["logger"]["no_logs"],
        help="save logs or not",
    )

    parser.add_argument(
        "--wandb_tags",
        type=str,
        default=config["logger"]["wandb_tags"],
        help="tags for wandb, makes it easier to find it later again",
    )
    
    parser.add_argument(
        "--log_every_n_epochs",
        type=int,
        default=config["logger"]["log_every_n_epochs"],
        help="how many epochs are saved",
    )

    parser.add_argument(
        "--small_test",
        type=bool,
        default=config["logger"]["small_test"],
        help="if True only 2 volumes are used for training and validation, just for testing",
    )

    parser.add_argument(
            "--wandb_entity",
            type=str,
            default=config["logger"]["wandb_entity"],
            help="entity for wandb, connect to your own wandb account, if you want to use wandb",
        )

    args = parser.parse_args()
    if sum(args.split_ratio) > 1:
        raise ValueError(
            f"Invalid split ratio {args.split_ratio}: sum must be ≤ 1 "
            "(train + val ≤ 1; test ratio is implicit remaining part)."
        )

    return args



def config_logger(run_id, file_logging=False):
    """
    Configures logging to both the console and a file.
    """
    # Create a logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # Define formatter for log messages
    formatter = logging.Formatter("%(asctime)s \t %(levelname)s \t %(message)s")

    # Create a handler for console output
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    # Create a handler for file output
    if file_logging:
        if not os.path.exists("logs"):
            os.makedirs("logs")
        file_handler = logging.FileHandler("logs/" + f"{run_id}.log")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)

    # Add both handlers to the logger
    logger.addHandler(console_handler)
    if file_logging:
        logger.addHandler(file_handler)  # type: ignore

    def handle_uncaught_exception(exc_type, exc_value, exc_traceback):
        """
        Logs uncaught exceptions with stack traces.
        """
        allow_keyboard_interrupt = False
        if allow_keyboard_interrupt and issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        logger.error(
            "Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback)
        )
        logger.warning(
            "Warning: An error occurred\n"
            + "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))
        )

    sys.excepthook = handle_uncaught_exception



if __name__ == "__main__":
    run_id = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    print("RUN_ID: " + run_id)
    args = build_args()
    config_logger(run_id)

    # local logger
    logger = logging.getLogger()
    logger.info("Training started")
    print(main(args, run_id))
    logger.info("Training completed")
