from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import sqlite3
from typing import Optional

app = FastAPI(title="Federated Learning BYOC Backend")

from fastapi import Depends

def get_db():
    conn = sqlite3.connect("federated.db", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()

def init_db():
    conn = sqlite3.connect("federated.db")
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS datasets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            code TEXT
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS preprocessing (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            code TEXT
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS models (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            code TEXT
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS charts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            code TEXT
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS experiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            dataset_id INTEGER,
            preprocessing_id INTEGER,
            model_id INTEGER,
            chart_id INTEGER,
            is_active BOOLEAN DEFAULT 0
        )
    ''')
    conn.commit()
    conn.close()

init_db()

class CodePayload(BaseModel):
    name: str
    code: str

from pydantic import ConfigDict

class ExperimentPayload(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    name: str
    dataset_id: int
    preprocessing_id: int
    model_id: int
    chart_id: Optional[int] = None

@app.post("/api/datasets")
def create_dataset(payload: CodePayload, conn: sqlite3.Connection = Depends(get_db)):
    cursor = conn.cursor()
    cursor.execute("INSERT INTO datasets (name, code) VALUES (?, ?)", (payload.name, payload.code))
    conn.commit()
    return {"id": cursor.lastrowid}

@app.post("/api/preprocessing")
def create_preprocessing(payload: CodePayload, conn: sqlite3.Connection = Depends(get_db)):
    cursor = conn.cursor()
    cursor.execute("INSERT INTO preprocessing (name, code) VALUES (?, ?)", (payload.name, payload.code))
    conn.commit()
    return {"id": cursor.lastrowid}

@app.post("/api/models")
def create_model(payload: CodePayload, conn: sqlite3.Connection = Depends(get_db)):
    cursor = conn.cursor()
    cursor.execute("INSERT INTO models (name, code) VALUES (?, ?)", (payload.name, payload.code))
    conn.commit()
    return {"id": cursor.lastrowid}

@app.post("/api/charts")
def create_chart(payload: CodePayload, conn: sqlite3.Connection = Depends(get_db)):
    cursor = conn.cursor()
    cursor.execute("INSERT INTO charts (name, code) VALUES (?, ?)", (payload.name, payload.code))
    conn.commit()
    return {"id": cursor.lastrowid}

@app.post("/api/experiments")
def create_experiment(payload: ExperimentPayload, conn: sqlite3.Connection = Depends(get_db)):
    cursor = conn.cursor()
    # Deactivate other experiments
    cursor.execute("UPDATE experiments SET is_active = 0")
    cursor.execute("""
        INSERT INTO experiments (name, dataset_id, preprocessing_id, model_id, chart_id, is_active)
        VALUES (?, ?, ?, ?, ?, 1)
    """, (payload.name, payload.dataset_id, payload.preprocessing_id, payload.model_id, payload.chart_id))
    conn.commit()
    return {"id": cursor.lastrowid, "status": "Experiment activated"}

@app.get("/api/current_experiment")
def get_current_experiment(conn: sqlite3.Connection = Depends(get_db)):
    cursor = conn.cursor()
    exp = cursor.execute("SELECT * FROM experiments WHERE is_active = 1 LIMIT 1").fetchone()
    if not exp:
        raise HTTPException(status_code=404, detail="No active experiment")

    dataset = cursor.execute("SELECT code FROM datasets WHERE id = ?", (exp["dataset_id"],)).fetchone()
    preprocessing = cursor.execute("SELECT code FROM preprocessing WHERE id = ?", (exp["preprocessing_id"],)).fetchone()
    model = cursor.execute("SELECT code FROM models WHERE id = ?", (exp["model_id"],)).fetchone()
    chart = None
    if exp["chart_id"]:
        chart = cursor.execute("SELECT code FROM charts WHERE id = ?", (exp["chart_id"],)).fetchone()

    return {
        "experiment_id": exp["id"],
        "name": exp["name"],
        "dataset_code": dataset["code"] if dataset else None,
        "preprocessing_code": preprocessing["code"] if preprocessing else None,
        "model_code": model["code"] if model else None,
        "chart_code": chart["code"] if chart else None
    }
