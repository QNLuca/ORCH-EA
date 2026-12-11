import json
import os
import uuid
from typing import Dict, Any, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, HttpUrl, ConfigDict, Field
import redis

from benchmark import run_comparative_suite
from orchestrator import EmbeddingAwareOrchestrator
from loadLp import LoadLp
from benchmark import execute_files_benchmark

from dotenv import load_dotenv

import traceback
import logging
from utils.leapBudget import init_budget_once, get_status, reset_budget
from version import __version__

#carica le variabili contenute nel file .env
load_dotenv()

REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))

app = FastAPI(
    title="QUBO Orchestrator API",
    description="API Asincrona per la risoluzione distribuita di problemi QUBO da file .lp"
)

redis_client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)

#inizializzo l'orchestratore emebedding-aware
orchestrator = EmbeddingAwareOrchestrator(
    policy_name='embedding_aware',
    max_iter=10,
    convergence=3
)

benchmark_status = {
    "code_version": f"{__version__}",
    "test_type": "normal",
    "running": False,
    "current_file": None,
    "completed": 0,
    "total": 0,
    "error": ""
}

### MODELLI DI RICHIESTA E RISPOSTA ###
class LPUrlRequest(BaseModel):
    model_config = ConfigDict(use_attribute_docstrings=True)

    lp_url: HttpUrl  = Field(      
        examples=["https://qplib.zib.de/lp/QPLIB_5881.lp"]
        )
    """
    URL al file .lp da elaborare.
    """
    lagrange_multiplier: Optional[float] = 0
    """
    Fattore di penalizzazione applicato per la conversione dei vincoli dell'istanza in termini quadratici di energia nel BQM.
    \n0 = auto.
    """
    max_iter: Optional[int] = 5
    """
    Numero massimo di iterazioni per l'orchestratore.
    """
    convergence: Optional[int] = 2
    """
    Soglia di convergenza all'energia minima oltre la quale terminare anticipatamente la risoluzione.
    """
    chain_strength_prefactor: Optional[float] = 0
    """
    Prefactor usato per scaling della chain strength. Per problemi non patologici il range raccomandato è tra [0.5-2].
    \n0 = auto.
    """
    real_qpu: bool = False
    """
    Seleziona path QPU reale o risolvi in locale.
    """
    verbose: Optional[bool] = False
    """
    Stampa più informazioni sull'esecuzione dell'orchestratore.
    """

class BenchmarkRequest(BaseModel): 
    model_config = ConfigDict(use_attribute_docstrings=True)

    regret_test: Optional[bool] = False
    """
    Avvia un benchmark sui file locali eseguendo i sottoproblemi sia sul ramo quantistico che sul ramo classico e calcola la metrica di routing regret.
    """
    ablation_test: Optional[bool] = False
    """
    Avvia un ablation test sui file locali tra le policy embedding_aware, only_features e only_EA. Vengono eseguite tre risoluzioni a istanza con tre differenti seed.
    """
    real_qpu: bool = False
    """
    Seleziona path QPU reale o risolvi in locale.
    """
    n_instances: Optional[int] = 45
    """
    Indica il numero di istanze su cui effettuare i test. Valori disponibili: 45, 30, 20, 5.
    """

class ResetBudgetRequest(BaseModel):
    model_config = ConfigDict(use_attribute_docstrings=True)

    confirm: bool = False
    """
    Conferma il reset del budget Leap a 180s.
    """

class JobSubmitResponse(BaseModel):
    job_id: str
    status: str
    message: str

def run_pipeline(job_id: str, req: LPUrlRequest):
    """Esegue la pipeline di download, parsing e risoluzione aggiornando lo stato su Redis."""
    try:
        #stato iniziale
        redis_client.set(f"job:{job_id}", json.dumps(
             {"status": "PROCESSING", 
              "progress": "Il file .lp è in fase di download e risoluzione..."}))

        #download e parsing del file .lp
        lagrange_mult = req.lagrange_multiplier if req.lagrange_multiplier else None

        subqubo_obj, meta = LoadLp.load_qubo_lp(str(req.lp_url), lagrange_multiplier=lagrange_mult)

        if req.max_iter:
            orchestrator.max_iter = req.max_iter

        if req.convergence:
            orchestrator.convergence = req.convergence  
        
        if req.verbose:
            meta['verbose'] = True

        meta["chain_strength_prefactor"] = req.chain_strength_prefactor if req.chain_strength_prefactor else None


        redis_client.set(f"job:{job_id}", json.dumps(
             {"status": "PROCESSING", 
              "progress": "Risoluzione del problema con metodo embedding-aware..."}))

        #risoluzione embedding-aware
        result = orchestrator.solve(subqubo_obj, meta, req.real_qpu)

        final_payload = {
            "status": "COMPLETED",
            "lp_url": str(req.lp_url),
            "num_variables": len(subqubo_obj.variables),
            "result": result
        }

        #salvo risultato su Redis
        redis_client.setex(f"job:{job_id}", 86400, json.dumps(final_payload, default=str))

    except Exception as e:
        tb_str = traceback.format_exc()
        logging.error(f"[JOB FAILED {job_id}] Errore pipeline EA:\n{tb_str}")

        error_payload = {
            "status": "FAILED",
            "error": str(e)
        }
        redis_client.setex(f"job:{job_id}", 86400, json.dumps(error_payload, default=str))

def run_benchmark_pipeline(job_id: str, req: LPUrlRequest):
    """
    Esegue pipeline per scaricare file .lp ed eseguire il benchmark comparativo di tutte le policy implementate.
    """
    try:
        #stato iniziale
        redis_client.set(f"job:{job_id}", json.dumps({
            "status": "PROCESSING", 
            "progress": "Il file .lp è in fase di download e risoluzione..."
        }))

        #parsing del file .lp
        lagrange_mult = req.lagrange_multiplier if req.lagrange_multiplier else None

        subqubo_obj, meta = LoadLp.load_qubo_lp(str(req.lp_url), lagrange_mult)

        if req.max_iter:
                orchestrator.max_iter = req.max_iter
        
        if req.convergence:
                orchestrator.convergence = req.convergence

        if req.verbose:
                meta['verbose'] = True

        meta["chain_strength_prefactor"] = req.chain_strength_prefactor if req.chain_strength_prefactor else None


        redis_client.set(f"job:{job_id}", json.dumps({
            "status": "PROCESSING", 
            "progress": f"Benchmark comparativo in corso (Variabili: {len(subqubo_obj.variables)})..."
        }))

        #eseguo benchmark comparativo presente in benchmark.py
        benchmark_results = run_comparative_suite(
            bqm=subqubo_obj,
            orchestratorEA=orchestrator,
            max_iter=req.max_iter,
            convergence=req.convergence,
            meta = meta,
            real_qpu_path = req.real_qpu
        )

        #formattazione e salvataggio dei risultati
        final_payload = {
            "status": "COMPLETED",
            "type": "BENCHMARK",
            "lp_url": str(req.lp_url),
            "num_variables": len(subqubo_obj.variables),
            "results": benchmark_results
        }

        #salva su Redis con TTL di 24 ore
        redis_client.setex(f"job:{job_id}", 86400, json.dumps(final_payload, default=str))

    except Exception as e:
        #stampa il traceback nei log di sistema
        tb_str = traceback.format_exc()
        logging.error(f"[JOB FAILED {job_id}] Errore pipeline:\n{tb_str}")

        error_payload = {
            "status": "FAILED",
            "type": "BENCHMARK",
            "error": str(e)
        }
        redis_client.setex(f"job:{job_id}", 86400, json.dumps(error_payload, default=str))

def background_benchmark_task(req: BenchmarkRequest):
    global benchmark_status

    init_budget_once()  #inizializza solo la prima volta a 180s 
    print("Leap budget:", get_status())
    
    if req.ablation_test:
        test_type = "ablation"
    elif req.regret_test:
        test_type = "regret"
    else: 
        test_type = "normal"

    n_instances = req.n_instances

    benchmark_status['test_type'] = test_type
    benchmark_status["running"] = True
    try:
        execute_files_benchmark(orchestratorEA=orchestrator, status_dict=benchmark_status, test_type =test_type, n_instances=n_instances, real_qpu_path = req.real_qpu)
    except Exception as e:
        #stampa il traceback nei log di sistema
        tb_str = traceback.format_exc()
        logging.error(f"[JOB FAILED] Errore benchmark file locali:\n{tb_str}")
        
    finally:
        benchmark_status["running"] = False

### ENDPOINT API ###

@app.post("/solve-ea-lp", response_model=JobSubmitResponse, status_code=202)
def solve_lp_from_url(request: LPUrlRequest, background_tasks: BackgroundTasks):
    """
    Riceve l'URL di un file .lp e lo elabora con strategia embedding-aware.
    """

    job_id = str(uuid.uuid4())
    background_tasks.add_task(run_pipeline, job_id, request)
    
    return JobSubmitResponse(
        job_id=job_id,
        status="PROCESSING",
        message="Il file .lp è in fase di download e risoluzione."
    )

@app.post("/benchmark-lp", response_model=JobSubmitResponse, status_code=202)
def benchmark_lp_from_url(request: LPUrlRequest, background_tasks: BackgroundTasks):
    """
    Riceve l'URL di un file .lp ed esegue il benchmark comparativo di ogni policy implementata.
    """

    job_id = str(uuid.uuid4())
    background_tasks.add_task(run_benchmark_pipeline, job_id, request)
    
    return JobSubmitResponse(
        job_id=job_id,
        status="PROCESSING",
        message="Il file .lp è in fase di elaborazione per il benchmark comparativo."
    )

@app.post("/benchmark-local-files")
def start_benchmark(request: BenchmarkRequest, background_tasks: BackgroundTasks):
    if benchmark_status["running"]:
        raise HTTPException(status_code=400, detail="Un benchmark è già in esecuzione!")

    if request.ablation_test and request.regret_test:
        raise HTTPException(
            status_code=400,
            detail="Ablation test e regret test non possono essere eseguiti contemporaneamente."
        )

    if request.n_instances not in [45,30,20,16,5]:
        raise HTTPException(
            status_code=400,
            detail="Il numero di istanze deve essere specificato tra i seguenti valori: 45, 30, 20, 16, 5."
        )
    
    background_tasks.add_task(background_benchmark_task, request)
    return {"message": "Benchmark avviato con successo in background."}

@app.post("/reset-leap-budget")
def reset_leap_budget(request: ResetBudgetRequest):
    if not request.confirm:
        raise HTTPException(
            status_code=400,
            detail="Budget NON reimpostato: impostare confirm=true se si vuole procedere."
        )
    
    status = reset_budget()
    return {"status": "OK", "budget": status}

@app.get("/benchmark-local-files-status")
def get_benchmark_status():
    return {**benchmark_status, "leap_budget": get_status()}

@app.get("/status/{job_id}")
def get_job_status(job_id: str) -> Dict[str, Any]:
    """
    Recupera lo stato corrente o il risultato di un job inviato in precedenza.
    """

    raw_data = redis_client.get(f"job:{job_id}")
    
    if not raw_data:
        raise HTTPException(status_code=404, detail=f"Job ID '{job_id}' non trovato o scaduto.")
    
    return json.loads(raw_data)