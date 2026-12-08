from pydantic import BaseModel, Field


class Measurements(BaseModel):
    chest: float = Field(gt=0)
    waist: float = Field(gt=0)
    hips: float = Field(gt=0)


class SizeRecommendationRequest(BaseModel):
    product_id: str
    measurements: Measurements
    in_stock: list[str] | None = None


class ColorMatchRequest(BaseModel):
    product_id: str
    mode: str = Field(pattern="^(contrast|matching|best)$")
    colour: str | None = None


class RecommendationRequest(BaseModel):
    product_id: str
    customer_id: str | None = None
    limit: int = Field(default=4, ge=1, le=50)


class FutureForecastRequest(BaseModel):
    horizon: int = Field(default=6, ge=1, le=24)


class TryOnRequest(BaseModel):
    product_id: str
    color: str | None = None
    size: str | None = None
    subject_type: str | None = None
    subject_ref: str | None = None


class FitProfile(BaseModel):
    """Body + garment inputs for the trained fit classifier."""
    weight_lbs: float | None = Field(default=None, gt=0)
    height_in: float | None = Field(default=None, gt=0)
    age: float | None = Field(default=None, gt=0)
    bust_band: float | None = Field(default=None, gt=0)
    bust_cup: str | None = None
    body_type: str | None = None
    category: str | None = None
    rented_for: str | None = None


class FitPredictRequest(FitProfile):
    size: float = Field(gt=0)
