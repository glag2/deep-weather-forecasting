"""Configurazione dichiarativa del prototipo di fusione con il satellite."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

DYNAMIC_VARIABLES: tuple[str, ...] = (
    "d2m",
    "msl",
    "q700",
    "sd",
    "sf",
    "sp",
    "t2m",
    "t500",
    "t850",
    "tcc",
    "tcwv",
    "tp",
    "u10",
    "v10",
    "z500",
)

# Limiti fisici applicati solo in inferenza. ``None`` significa nessun vincolo su quel lato.
PHYSICAL_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "q700": (0.0, None),
    "sd": (0.0, None),
    "sf": (0.0, None),
    "sp": (0.0, None),
    "tcc": (0.0, 1.0),
    "tcwv": (0.0, None),
    "tp": (0.0, None),
    "msl": (0.0, None),
}

# Variabili su cui la struttura spaziale conta piu' del valore puntuale: ricevono
# anche una componente di CRPS su campi mediati spazialmente.
POOLED_VARIABLES: tuple[str, ...] = ("tp", "tcc")


class SatelliteFusionConfig(BaseModel):
    """Iperparametri del prototipo di fusione con il satellite.

    Il modello lavora su una griglia rettangolare regolare: nessuna mesh sferica.
    La piramide multiscala usa attenzione a finestre spostate ai livelli ad alta
    risoluzione e attenzione densa al livello piu' compresso.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    grid_height: int = Field(default=261, gt=0)
    grid_width: int = Field(default=401, gt=0)
    variables: tuple[str, ...] = DYNAMIC_VARIABLES

    input_slots: int = Field(default=3, gt=0)
    output_slots: int = Field(default=4, gt=0)
    static_channels: int = Field(default=4, ge=0)

    satellite_slots: int = Field(default=8, ge=0)
    satellite_classes: int = Field(default=4, gt=0)

    patch_size: int = Field(default=4, gt=0)
    dim: int = Field(default=192, gt=0)
    depths: tuple[int, ...] = (4, 4, 4)
    heads: tuple[int, ...] = (3, 6, 12)
    window: int = Field(default=8, gt=1)
    mlp_ratio: float = Field(default=4.0, gt=0)
    swiglu_clamp: float = Field(default=10.0, gt=0)

    noise_dim: int = Field(default=0, ge=0)
    epistemic_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)

    residual_target: bool = True
    apply_bounds: bool = True
    use_checkpoint: bool = False

    @property
    def n_variables(self) -> int:
        return len(self.variables)

    @property
    def n_levels(self) -> int:
        return len(self.depths)

    def level_dim(self, level: int) -> int:
        return self.dim * (2**level)

    @model_validator(mode="after")
    def _check(self) -> SatelliteFusionConfig:
        if len(self.depths) != len(self.heads):
            raise ValueError("depths e heads devono avere la stessa lunghezza")
        if not self.variables:
            raise ValueError("serve almeno una variabile dinamica")
        if len(set(self.variables)) != len(self.variables):
            raise ValueError("variabili duplicate")
        for level, heads in enumerate(self.heads):
            dim = self.level_dim(level)
            if dim % heads != 0:
                raise ValueError(f"livello {level}: dim {dim} non divisibile per heads {heads}")
            if (dim // heads) % 4 != 0:
                raise ValueError(
                    f"livello {level}: head_dim {dim // heads} non multiplo di 4 (RoPE 2D)"
                )
        min_side = min(self.grid_height, self.grid_width) // self.patch_size
        if min_side < 2 ** (self.n_levels - 1):
            raise ValueError("troppi livelli per la risoluzione dei token richiesta")
        return self

    def bounds_tensor_spec(self) -> list[tuple[float | None, float | None]]:
        return [PHYSICAL_BOUNDS.get(name, (None, None)) for name in self.variables]
