import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from opacus import PrivacyEngine


# ============================================================
# GENERATOR
# ============================================================

class MixedGenerator(nn.Module):

    def __init__(
        self,
        noise_dim,
        category_sizes,
        numerical_dim
    ):
        super().__init__()

        self.category_sizes = list(
            category_sizes
        )

        self.numerical_dim = numerical_dim

        self.shared = nn.Sequential(
            nn.Linear(noise_dim, 128),
            nn.ReLU(),

            nn.Linear(128, 256),
            nn.ReLU(),

            nn.Linear(256, 256),
            nn.ReLU()
        )

        self.cat_heads = nn.ModuleList([
            nn.Linear(256, size)
            for size in self.category_sizes
        ])

        self.num_head = nn.Linear(
            256,
            numerical_dim
        )

    def forward(self, z):

        h = self.shared(z)

        categorical = [
            F.softmax(
                head(h),
                dim=1
            )
            for head in self.cat_heads
        ]

        numerical = self.num_head(h)

        return categorical, numerical


# ============================================================
# DISCRIMINATOR
# ============================================================

class Discriminator(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2),

            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),

            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),

            nn.Linear(64, 1)
        )

    def forward(self, x):

        return self.network(x).view(-1)


# ============================================================
# DP-GAN
# ============================================================

class DPGAN:

    def __init__(
        self,
        category_sizes,
        numerical_dim,
        noise_dim=64,
        lr=2e-4,
        lambda_cat=5.0,
        lambda_num=1.0,
        condition_weights=None,
        condition_head_index=None,
        device=None
    ):

        self.device = device or (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.category_sizes = list(
            category_sizes
        )

        self.numerical_dim = numerical_dim
        self.noise_dim = noise_dim
        self.lr = lr

        self.lambda_cat = lambda_cat
        self.lambda_num = lambda_num

        # ----------------------------------------------------
        # Optional diagnosis/condition priority weights.
        #
        # These weights only affect the generator utility
        # objective. They do not modify the original records
        # and do not change the DP-SGD mechanism.
        # ----------------------------------------------------

        self.condition_weights = (
            np.asarray(
                condition_weights,
                dtype=np.float32
            )
            if condition_weights is not None
            else None
        )

        self.condition_head_index = (
            condition_head_index
        )

        self.epsilon = None
        self.delta = None

        # ----------------------------------------------------
        # Generator
        # ----------------------------------------------------

        self.G = MixedGenerator(
            noise_dim,
            category_sizes,
            numerical_dim
        ).to(self.device)

        # ----------------------------------------------------
        # Discriminator
        # ----------------------------------------------------

        input_dim = (
            sum(category_sizes)
            + numerical_dim
        )

        self.D = Discriminator(
            input_dim
        ).to(self.device)


    # ========================================================
    # FLATTEN GENERATED DATA
    # ========================================================

    def _flatten_generated(
        self,
        categorical,
        numerical
    ):

        return torch.cat(
            categorical + [numerical],
            dim=1
        )


    # ========================================================
    # CATEGORICAL UTILITY LOSS
    # ========================================================

    def _categorical_utility_loss(
        self,
        fake_cat,
        real_cat
    ):

        loss = torch.tensor(
            0.0,
            device=self.device
        )

        start = 0

        for head_index, (
            size,
            fake_probs
        ) in enumerate(
            zip(
                self.category_sizes,
                fake_cat
            )
        ):

            real_segment = real_cat[
                :,
                start:start + size
            ]

            # Real categorical frequencies
            real_frequency = (
                real_segment.mean(
                    dim=0
                )
            )

            # Synthetic categorical frequencies
            fake_frequency = (
                fake_probs.mean(
                    dim=0
                )
            )

            # ------------------------------------------------
            # CONDITION / DIAGNOSIS WEIGHTING
            # ------------------------------------------------

            if (
                self.condition_weights is not None
                and
                self.condition_head_index
                == head_index
                and
                len(self.condition_weights)
                == size
            ):

                weights = torch.as_tensor(
                    self.condition_weights,
                    dtype=fake_frequency.dtype,
                    device=self.device
                )

                # Normalize weights so the overall scale
                # of the utility loss remains stable.
                weights = (
                    weights
                    /
                    weights.mean().clamp_min(
                        1e-8
                    )
                )

                loss = loss + torch.mean(
                    weights
                    *
                    (
                        fake_frequency
                        -
                        real_frequency
                    ).pow(2)
                )

            else:

                loss = loss + F.mse_loss(
                    fake_frequency,
                    real_frequency
                )

            start += size

        return loss / max(
            len(self.category_sizes),
            1
        )


    # ========================================================
    # NUMERICAL UTILITY LOSS
    # ========================================================

    def _numerical_utility_loss(
        self,
        fake_num,
        real_num
    ):

        # Synthetic mean
        fake_mean = fake_num.mean(
            dim=0
        )

        # Real mean
        real_mean = real_num.mean(
            dim=0
        )

        # Synthetic standard deviation
        fake_std = fake_num.std(
            dim=0,
            unbiased=False
        )

        # Real standard deviation
        real_std = real_num.std(
            dim=0,
            unbiased=False
        )

        return (
            F.mse_loss(
                fake_mean,
                real_mean
            )
            +
            F.mse_loss(
                fake_std,
                real_std
            )
        )


    # ========================================================
    # TRAINING
    # ========================================================

    def fit(
        self,
        X,
        epochs=30,
        batch_size=64,
        target_epsilon=5.0,
        delta=1e-5,
        progress_callback=None,
        use_dp=True
    ):

        # ----------------------------------------------------
        # Dataset
        # ----------------------------------------------------

        dataset = TensorDataset(
            torch.tensor(
                X,
                dtype=torch.float32
            )
        )

        effective_batch = min(
            batch_size,
            len(dataset)
        )

        if effective_batch < 2:
            raise ValueError(
                "At least two records are required."
            )

        loader = DataLoader(
            dataset,
            batch_size=effective_batch,
            shuffle=True,
            drop_last=False
        )

        # ----------------------------------------------------
        # Optimizers
        # ----------------------------------------------------

        optimizer_D = torch.optim.Adam(
            self.D.parameters(),
            lr=self.lr,
            betas=(0.5, 0.9)
        )

        optimizer_G = torch.optim.Adam(
            self.G.parameters(),
            lr=self.lr,
            betas=(0.5, 0.9)
        )

        criterion = nn.BCEWithLogitsLoss()

        # ----------------------------------------------------
        # PRIVACY ENGINE
        #
        # use_dp=True:
        #     discriminator is trained with Opacus DP-SGD.
        #
        # use_dp=False:
        #     normal GAN discriminator training is used.
        #
        # This switch is mainly for the ablation experiment.
        # The default remains True so the original model is
        # unchanged.
        # ----------------------------------------------------

        privacy_engine = None

        if use_dp:

            privacy_engine = PrivacyEngine()

            self.D, optimizer_D, loader = (
                privacy_engine.make_private_with_epsilon(
                    module=self.D,
                    optimizer=optimizer_D,
                    data_loader=loader,
                    target_epsilon=target_epsilon,
                    target_delta=delta,
                    epochs=epochs,
                    max_grad_norm=1.0
                )
            )

        # ----------------------------------------------------
        # CATEGORICAL DIMENSION
        # ----------------------------------------------------

        categorical_dim = sum(
            self.category_sizes
        )

        # ----------------------------------------------------
        # TRAINING LOOP
        # ----------------------------------------------------

        for epoch in range(epochs):

            for (real,) in loader:

                real = real.to(
                    self.device
                )

                current_batch = (
                    real.size(0)
                )

                real_cat = real[
                    :,
                    :categorical_dim
                ]

                real_num = real[
                    :,
                    categorical_dim:
                ]

                ones = torch.ones(
                    current_batch,
                    device=self.device
                )

                zeros = torch.zeros(
                    current_batch,
                    device=self.device
                )

                # =================================================
                # DISCRIMINATOR
                # =================================================

                optimizer_D.zero_grad(
                    set_to_none=True
                )

                z = torch.randn(
                    current_batch,
                    self.noise_dim,
                    device=self.device
                )

                fake_cat, fake_num = (
                    self.G(z)
                )

                fake_for_D = (
                    self._flatten_generated(
                        fake_cat,
                        fake_num.detach()
                    )
                )

                real_output = self.D(
                    real
                )

                fake_output = self.D(
                    fake_for_D
                )

                loss_D = (
                    criterion(
                        real_output,
                        ones
                    )
                    +
                    criterion(
                        fake_output,
                        zeros
                    )
                )

                # -------------------------------------------------
                # DP MODE
                #
                # Opacus requires:
                # backward -> optimizer.step()
                # -------------------------------------------------

                loss_D.backward()

                optimizer_D.step()

                # =================================================
                # GENERATOR
                # =================================================

                optimizer_G.zero_grad(
                    set_to_none=True
                )

                z = torch.randn(
                    current_batch,
                    self.noise_dim,
                    device=self.device
                )

                fake_cat, fake_num = (
                    self.G(z)
                )

                fake_for_D = (
                    self._flatten_generated(
                        fake_cat,
                        fake_num
                    )
                )

                # -------------------------------------------------
                # DP-SGD hooks must be disabled while updating the
                # generator because the discriminator is not being
                # optimized during this step.
                #
                # For a normal GAN ablation, the discriminator is
                # an ordinary PyTorch module and has no Opacus
                # hooks, so no hook operation is required.
                # -------------------------------------------------

                if use_dp:

                    self.D.disable_hooks()

                try:

                    fake_output = self.D(
                        fake_for_D
                    )

                    # Adversarial generator loss
                    adversarial_loss = (
                        criterion(
                            fake_output,
                            ones
                        )
                    )

                    # Categorical utility
                    categorical_loss = (
                        self._categorical_utility_loss(
                            fake_cat,
                            real_cat
                        )
                    )

                    # Numerical utility
                    numerical_loss = (
                        self._numerical_utility_loss(
                            fake_num,
                            real_num
                        )
                    )

                    # ------------------------------------------------
                    # TOTAL GENERATOR LOSS
                    #
                    # loss_G =
                    # adversarial loss
                    # + lambda_cat * categorical utility
                    # + lambda_num * numerical utility
                    #
                    # For the baseline GAN:
                    # lambda_cat = 0
                    # lambda_num = 0
                    #
                    # Therefore only adversarial loss is used.
                    # ------------------------------------------------

                    loss_G = (
                        adversarial_loss
                        +
                        self.lambda_cat
                        *
                        categorical_loss
                        +
                        self.lambda_num
                        *
                        numerical_loss
                    )

                    loss_G.backward()

                finally:

                    if use_dp:

                        self.D.enable_hooks()

                optimizer_G.step()

            # =====================================================
            # PROGRESS CALLBACK
            # =====================================================

            if progress_callback:

                progress_callback(
                    epoch + 1,
                    epochs,

                    float(
                        loss_D.detach().cpu()
                    ),

                    float(
                        loss_G.detach().cpu()
                    ),

                    float(
                        categorical_loss.detach().cpu()
                    ),

                    float(
                        numerical_loss.detach().cpu()
                    )
                )

        # --------------------------------------------------------
        # PRIVACY ACCOUNTING
        # --------------------------------------------------------

        if use_dp:

            self.epsilon = (
                privacy_engine.get_epsilon(
                    delta
                )
            )

            self.delta = delta

        else:

            # No DP guarantee exists for the baseline GAN.
            self.epsilon = None
            self.delta = None

        return self.epsilon


    # ========================================================
    # GENERATE SYNTHETIC COMPONENTS
    # ========================================================

    @torch.no_grad()
    def sample_components(
        self,
        n
    ):

        self.G.eval()

        z = torch.randn(
            n,
            self.noise_dim,
            device=self.device
        )

        categorical, numerical = (
            self.G(z)
        )

        categorical = [
            x.cpu().numpy()
            for x in categorical
        ]

        numerical = (
            numerical.cpu().numpy()
        )

        return (
            categorical,
            numerical
        )


    # ========================================================
    # SAVE MODEL
    # ========================================================

    def save_bundle(
        self,
        path,
        preprocessor,
        metadata=None
    ):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        bundle = {

            "generator_state_dict": {
                k: v.detach().cpu()
                for k, v
                in self.G.state_dict().items()
            },

            "category_sizes":
                self.category_sizes,

            "numerical_dim":
                self.numerical_dim,

            "noise_dim":
                self.noise_dim,

            "lr":
                self.lr,

            "lambda_cat":
                self.lambda_cat,

            "lambda_num":
                self.lambda_num,

            "condition_weights":
                self.condition_weights,

            "condition_head_index":
                self.condition_head_index,

            "epsilon":
                self.epsilon,

            "delta":
                self.delta,

            "preprocessor":
                preprocessor,

            "metadata":
                metadata or {}
        }

        with open(
            path,
            "wb"
        ) as f:

            pickle.dump(
                bundle,
                f,
                protocol=pickle.HIGHEST_PROTOCOL
            )


    # ========================================================
    # LOAD MODEL
    # ========================================================

    @staticmethod
    def load_bundle(
        path,
        device=None
    ):

        with open(
            path,
            "rb"
        ) as f:

            bundle = pickle.load(f)

        model = DPGAN(

            category_sizes=
                bundle["category_sizes"],

            numerical_dim=
                bundle["numerical_dim"],

            noise_dim=
                bundle["noise_dim"],

            lr=
                bundle.get(
                    "lr",
                    2e-4
                ),

            lambda_cat=
                bundle.get(
                    "lambda_cat",
                    5.0
                ),

            lambda_num=
                bundle.get(
                    "lambda_num",
                    1.0
                ),

            condition_weights=
                bundle.get(
                    "condition_weights"
                ),

            condition_head_index=
                bundle.get(
                    "condition_head_index"
                ),

            device=device
        )

        model.G.load_state_dict(
            bundle[
                "generator_state_dict"
            ]
        )

        model.epsilon = (
            bundle.get(
                "epsilon"
            )
        )

        model.delta = (
            bundle.get(
                "delta"
            )
        )

        return (
            model,
            bundle["preprocessor"],
            bundle
        )