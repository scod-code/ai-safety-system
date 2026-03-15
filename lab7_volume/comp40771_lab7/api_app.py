from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import time
import random

app = FastAPI(title="COMP40771 API")

orders = {}
order_id = 1

class Order(BaseModel):
    item: str
    quantity: int

@app.get("/health")
def health():
    return {"status": "ok", "time": int(time.time())}

@app.post("/v1/orders", status_code=201)
def create_order(order: Order):
    global order_id
    if order.quantity <= 0:
        raise HTTPException(status_code=400, detail="Quantity must be positive")

    oid = order_id
    order_id += 1
    orders[oid] = order.dict()
    return {"id": oid, **orders[oid]}

@app.get("/v1/orders/{oid}")
def get_order(oid: int):
    if oid not in orders:
        raise HTTPException(status_code=404, detail="Order not found")
    return {"id": oid, **orders[oid]}

@app.get("/v1/slow")
def slow():
    time.sleep(random.uniform(0.2, 1.5))
    return {"ok": True}