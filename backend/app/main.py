from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .config import settings
from .schemas.ai import (
    SizeRecommendationRequest,
    ColorMatchRequest,
    RecommendationRequest,
    FutureForecastRequest,
    TryOnRequest,
    FitPredictRequest,
)
from .services import ai
from .services import colour_match
from .services import analytics
from .services import auth
from .services import customers_store
from .services import orders_store
from .services import products_store
from .services import reviews_store
from .services import fit_model
from .services import models_overview
from .services import retail_repeat
from .services import hm_churn
from .services import stock_planner

import json
from pathlib import Path

_ML = Path(__file__).resolve().parents[2] / "ml"

app = FastAPI(title=settings.app_name, version="0.2.0")

# Allow the Vite storefront (any localhost port in dev) to call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=False,
)


@app.get("/health")
def health():
    return {"status": "ok", "environment": settings.environment}


@app.post("/api/ai/size-recommendation")
def ai_size(payload: SizeRecommendationRequest):
    m = payload.measurements
    return ai.size_recommendation(payload.product_id, m.chest, m.waist, m.hips, payload.in_stock)


@app.post("/api/ai/color-match")
def ai_color(payload: ColorMatchRequest):
    return colour_match.complete_the_look(payload.product_id, payload.colour, payload.mode)


class LookSlot(BaseModel):
    category: str
    colour: str


class LookRequest(BaseModel):
    slots: list[LookSlot]
    gender: str | None = None


class ColourSuggestRequest(BaseModel):
    product_id: str
    colour: str | None = None


@app.post("/api/ai/colour-look")
def ai_colour_look(payload: LookRequest):
    """Build a look from desired colours; checks stock and substitutes when sold out."""
    return colour_match.build_look([s.model_dump() for s in payload.slots], payload.gender)


@app.post("/api/ai/colour-suggest")
def ai_colour_suggest(payload: ColourSuggestRequest):
    """Suggest harmonising colours (with in-stock pieces) for a product's colourway."""
    return colour_match.suggest_colours(payload.product_id, payload.colour)


@app.post("/api/ai/recommendations")
def ai_recommendations(payload: RecommendationRequest):
    return ai.recommendations(payload.product_id, payload.limit)


@app.post("/api/ai/forecast")
def ai_forecast():
    return ai.forecast()


@app.post("/api/ai/forecast-future")
def ai_forecast_future(payload: FutureForecastRequest):
    return ai.forecast_future(payload.horizon)


@app.post("/api/ai/try-on")
def ai_try_on(payload: TryOnRequest):
    return ai.try_on(payload.product_id, payload.color, payload.size, payload.subject_type)


@app.post("/api/ai/fit-predict")
def ai_fit_predict(payload: FitPredictRequest):
    """Trained fit classifier: P(small/fit/large) for a given body + size, from the model
    the size-fit pipeline selected (ml/pipelines/size_fit_renttherunway, Phase 11)."""
    return fit_model.predict(payload.model_dump())


@app.get("/api/ai/model-comparison")
def ai_model_comparison():
    """Test metrics of all eight size-fit algorithms and the baseline (Phase 11 comparison.json)."""
    if fit_model.COMPARISON.exists():
        return json.loads(fit_model.COMPARISON.read_text(encoding="utf-8"))
    return {"status": "unavailable"}


_DEMAND_LR = _ML / "models" / "store_demand_forecast" / "artifacts" / "demand_lr.json"


@app.get("/api/ai/demand-model")
def ai_demand_model():
    """Trained Linear Regression demand model (H&M weekly history + forecast).

    Returns `unavailable` until transactions_train.csv is downloaded and
    ml/models/store_demand_forecast/train.py has produced the artifact.
    """
    if _DEMAND_LR.exists():
        return json.loads(_DEMAND_LR.read_text(encoding="utf-8"))
    return {"status": "unavailable"}


_DEMAND_BY_CATEGORY = _ML / "models" / "demand_by_category" / "artifacts" / "demand_by_category.json"


@app.get("/api/ai/demand-by-category")
def ai_demand_by_category():
    """Per-category weekly demand forecast (H&M, cleaned) with the backtest comparison
    against baselines. Produced by ml/models/demand_by_category/train.py."""
    if _DEMAND_BY_CATEGORY.exists():
        return json.loads(_DEMAND_BY_CATEGORY.read_text(encoding="utf-8"))
    return {"status": "unavailable"}


class StockPlanRequest(BaseModel):
    productId: str
    lastMonthUnits: float | None = None
    onHand: int | None = None


@app.get("/api/ai/stock-plan")
def ai_stock_plan():
    """Next-month stock plan for every SAFWA product: the category demand model's forecast
    change applied to each product's sales, plus a safety buffer from the model's test error."""
    return stock_planner.plan_all()


@app.post("/api/ai/stock-plan")
def ai_stock_plan_one(req: StockPlanRequest):
    """Stock plan for one product, optionally with the admin's own last-month sales and stock."""
    return stock_planner.plan_one(req.productId, req.lastMonthUnits, req.onHand)


_CUSTOMER_SEGMENTS = _ML / "models" / "customer_rfm_segments" / "artifacts" / "customer_segments.json"


@app.get("/api/ai/customer-segments")
def ai_customer_segments():
    """RFM K-Means customer segments (H&M purchase history), with the k-selection table
    and the held-out-weeks check. Produced by ml/models/customer_rfm_segments/train.py."""
    if _CUSTOMER_SEGMENTS.exists():
        return json.loads(_CUSTOMER_SEGMENTS.read_text(encoding="utf-8"))
    return {"status": "unavailable"}


_RECOMMENDATIONS = _ML / "models" / "product_recommendations" / "artifacts" / "recommendations.json"


@app.get("/api/ai/recommendations-model")
def ai_recommendations_model():
    """H&M recommender evaluation (MAP@12 vs baselines), examples and bought-together
    pairs. Produced by ml/models/product_recommendations/train.py."""
    if _RECOMMENDATIONS.exists():
        return json.loads(_RECOMMENDATIONS.read_text(encoding="utf-8"))
    return {"status": "unavailable"}


@app.get("/api/ai/retail-repeat-model")
def ai_retail_repeat_model():
    """Online Retail II: will a customer buy again in the next 90 days (11-phase pipeline,
    ml/pipelines/buy_again_online_retail). Test metrics, model comparison, high-value customers at risk."""
    return retail_repeat.summary()


@app.get("/api/ai/hm-churn-pipeline")
def ai_hm_churn_pipeline():
    """H&M churn, 11-phase pipeline (ml/pipelines/churn_hm): test and later-month metrics,
    model comparison, feature importance, today's risk bands and contact list (admin churn panel)."""
    return hm_churn.summary()


@app.post("/api/ai/hm-churn-predict")
def ai_hm_churn_predict(customer: dict):
    """P(buys again in the next 30 days) for one customer's purchase history, through the
    saved preprocessing and model. Missing fields fall back to training medians."""
    return hm_churn.predict(customer)


@app.get("/api/ai/models-overview")
def ai_models_overview():
    """Every trained model in one list: dataset, split, metric vs baseline, report path.
    All numbers are read from the models' saved artifacts (services/models_overview.py)."""
    return models_overview.overview()


@app.get("/api/ai/sentiment")
def ai_sentiment():
    """Review-sentiment summary: distribution, metrics and top issues (trained NB)."""
    return analytics.sentiment_summary()


class SentimentTextRequest(BaseModel):
    text: str = ""


@app.post("/api/ai/sentiment-predict")
def ai_sentiment_predict(payload: SentimentTextRequest):
    """Classify arbitrary feedback text with the trained Naive Bayes model."""
    return analytics.predict_sentiment(payload.text)


@app.get("/api/ai/sales")
def ai_sales():
    """Monthly sales + top/least sellers (aggregated from H&M transactions)."""
    return analytics.sales()


@app.get("/api/ai/geography")
def ai_geography():
    """Customers / orders / revenue by country (UCI Online Retail II)."""
    return analytics.geography()


# -------------------------------------------------------------------------
# Admin auth — server-side credential check + signed session token.
# -------------------------------------------------------------------------
class LoginPayload(BaseModel):
    user: str
    password: str


def _bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    return authorization.split(" ", 1)[1] if " " in authorization else authorization


def require_admin(authorization: str | None = Header(default=None)) -> str:
    """Dependency: require a valid admin Bearer token (role must be admin)."""
    claims = auth.verify_token(_bearer(authorization))
    if not claims or claims.get("role") != "admin":
        raise HTTPException(status_code=401, detail="Admin authentication required")
    return claims["subject"]


def require_customer(authorization: str | None = Header(default=None)) -> str:
    """Dependency: require a valid customer Bearer token; returns the email."""
    claims = auth.verify_token(_bearer(authorization))
    if not claims or claims.get("role") != "customer":
        raise HTTPException(status_code=401, detail="Customer authentication required")
    return claims["subject"]


@app.post("/api/admin/login")
def admin_login(payload: LoginPayload):
    if not auth.verify_credentials(payload.user, payload.password):
        raise HTTPException(status_code=401, detail="Incorrect username or password")
    user = payload.user.strip().lower()
    return {"token": auth.make_token(user, "admin"), "user": user}


@app.get("/api/admin/me")
def admin_me(user: str = Depends(require_admin)):
    return {"user": user}


# -------------------------------------------------------------------------
# Customer accounts — real sign-up / sign-in (PBKDF2-hashed, sqlite).
# -------------------------------------------------------------------------
class CustomerRegisterPayload(BaseModel):
    name: str
    email: str
    password: str


class CustomerLoginPayload(BaseModel):
    email: str
    password: str


@app.post("/api/customers/register")
def customer_register(payload: CustomerRegisterPayload):
    if len(payload.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters")
    try:
        acct = customers_store.register(payload.name, payload.email, payload.password)
    except customers_store.EmailTaken:
        raise HTTPException(status_code=409, detail="An account with that email already exists")
    return {"token": auth.make_token(acct["email"], "customer"), "customer": acct}


@app.post("/api/customers/login")
def customer_login(payload: CustomerLoginPayload):
    acct = customers_store.authenticate(payload.email, payload.password)
    if not acct:
        raise HTTPException(status_code=401, detail="Invalid email or password")
    return {"token": auth.make_token(acct["email"], "customer"), "customer": acct}


@app.get("/api/customers/me")
def customer_me(email: str = Depends(require_customer)):
    acct = customers_store.by_email(email)
    if not acct:
        raise HTTPException(status_code=401, detail="Account no longer exists")
    return {"customer": acct}


# -------------------------------------------------------------------------
# Custom products — server-side store (sqlite), mirrored to the frontend.
# -------------------------------------------------------------------------
class CustomProductPayload(BaseModel):
    id: str
    name: str
    category: str
    gender: str = "Unisex"
    priceUsd: float = 0
    tagline: str = ""
    description: str = ""
    colorName: str = ""
    colorSwatch: str = ""
    colorFamily: str = ""
    images: list[str] = []
    createdAt: int = 0


@app.get("/api/products/custom")
def list_custom_products():
    """All admin-added products, newest first (server source of truth)."""
    return {"products": products_store.list_all()}


@app.post("/api/products/custom")
def create_custom_product(payload: CustomProductPayload, _: str = Depends(require_admin)):
    return products_store.upsert(payload.model_dump())


@app.put("/api/products/custom/{product_id}")
def update_custom_product(product_id: str, payload: CustomProductPayload, _: str = Depends(require_admin)):
    data = payload.model_dump()
    data["id"] = product_id
    return products_store.upsert(data)


@app.delete("/api/products/custom/{product_id}")
def delete_custom_product(product_id: str, _: str = Depends(require_admin)):
    return {"deleted": products_store.delete(product_id)}


# -------------------------------------------------------------------------
# Orders — MOCK checkout. Records an order server-side; takes NO payment.
# -------------------------------------------------------------------------
class OrderItem(BaseModel):
    productId: str
    name: str = ""
    size: str = ""
    colorName: str = ""
    qty: int = 1
    priceUsd: float = 0


class OrderPayload(BaseModel):
    customerName: str = ""
    email: str = ""
    address: str = ""
    items: list[OrderItem] = []


@app.post("/api/orders")
def create_order(payload: OrderPayload, authorization: str | None = Header(default=None)):
    """Record a mock order (no payment is processed, no card data collected).

    If a valid customer token is sent, the order is linked to that account so it
    appears in the customer's order history; guests can still check out.
    """
    data = payload.model_dump()
    if not data["items"]:
        raise HTTPException(status_code=400, detail="Cannot place an empty order")
    claims = auth.verify_token(_bearer(authorization))
    customer_email = claims["subject"] if claims and claims.get("role") == "customer" else None
    return orders_store.create(data, customer_email)


@app.get("/api/orders")
def list_orders(_: str = Depends(require_admin)):
    """Admin-only: recent orders."""
    return {"orders": orders_store.list_all()}


@app.get("/api/orders/mine")
def my_orders(email: str = Depends(require_customer)):
    """The signed-in customer's own order history."""
    return {"orders": orders_store.for_customer(email)}


# -------------------------------------------------------------------------
# Reviews — stored server-side and classified by the trained sentiment model.
# -------------------------------------------------------------------------
class ReviewPayload(BaseModel):
    productId: str
    author: str = ""
    rating: int = 5
    text: str
    about: str = "product"  # "product" (the item) or "store" (shopping with SAFWA)


def _sentiment_label(text: str) -> str | None:
    pred = analytics.predict_sentiment(text)
    return pred.get("label") if pred.get("status") == "ok" else None


# Reviews written before the sentiment model was last retrained get the current model's label.
reviews_store.rescore(_sentiment_label)


@app.post("/api/reviews")
def create_review(payload: ReviewPayload):
    """Store a review. The Naive-Bayes text model labels the words; a neutral text takes the
    shopper's stars (reviews_store.sentiment_for)."""
    sentiment = _sentiment_label(payload.text)
    review = reviews_store.create(
        payload.productId, payload.author, payload.rating, payload.text, sentiment, payload.about
    )
    return review


@app.get("/api/reviews")
def list_reviews(product_id: str):
    """Reviews for one product (newest first)."""
    return {"reviews": reviews_store.for_product(product_id)}


@app.get("/api/reviews/summary")
def reviews_summary():
    """Sentiment breakdown of LIVE reviews, overall and split by product vs SAFWA-experience reviews."""
    return reviews_store.summary()
