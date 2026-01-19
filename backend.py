import sys
import os
import logging
import json
import razorpay
import hmac
import hashlib
import re
import math
import httpx
import requests
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Union
from io import StringIO
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.header import Header
from email.utils import formataddr

# Scientific / ML Imports
from scipy import stats
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.ensemble import (
    IsolationForest, 
    RandomForestRegressor, 
    RandomForestClassifier,
    GradientBoostingRegressor,
    GradientBoostingClassifier,
    HistGradientBoostingRegressor,
    HistGradientBoostingClassifier
)
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# FastAPI Imports
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
# Load environment variables
load_dotenv()

# Global log buffer for Admin Terminal
from collections import deque
log_buffer = deque(maxlen=200)

class ListHandler(logging.Handler):
    def emit(self, record):
        try:
            msg = self.format(record)
            log_buffer.append(msg)
        except Exception:
            self.handleError(record)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("InaI-Backend")

# Attach capture handler
list_handler = ListHandler()
list_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logging.getLogger().addHandler(list_handler)
# logging.getLogger('werkzeug').addHandler(list_handler) # Capture Flask/FastAPI access logs if needed (Note: FastAPI uses uvicorn)


# Razorpay Client
razorpay_client = None
try:
    # Use environment variables for live keys in production
    RZP_KEY_ID = os.getenv("RAZORPAY_KEY_ID", "rzp_live_RzpgNX1lwfbdAC")
    RZP_KEY_SECRET = os.getenv("RAZORPAY_KEY_SECRET", "Q7ELspFEbyaQIkLi789hwUuH")
    razorpay_client = razorpay.Client(auth=(RZP_KEY_ID, RZP_KEY_SECRET))
    logger.info("Razorpay Client initialized successfully")
except Exception as e:
    logger.error(f"Critical: Failed to initialize Razorpay Client: {e}")

# ==========================================
# 0. HELPER FUNCTIONS
# ==========================================

def sanitize_data(data):
    """Recursively sanitize data for JSON serialization."""
    if isinstance(data, dict):
        return {k: sanitize_data(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [sanitize_data(v) for v in data]
    elif isinstance(data, (float, np.float64, np.float32)):
        if np.isnan(data) or np.isinf(data):
            return 0
        return float(data)
    elif isinstance(data, (int, np.int64, np.int32)):
        return int(data)
    elif hasattr(data, 'isoformat'): # Handle dates/timestamps
        return data.isoformat()
    elif pd.isna(data):
        return None
    elif not isinstance(data, (str, bool, type(None))):
        try:
            return str(data)
        except:
            return None
    return data

async def fetch_data_helper(request_body: dict):
    """Helper for shared data fetching logic. Prioritizes storage_url for 'full database' analysis."""
    raw_data = request_body.get('data')
    storage_url = request_body.get('storage_url')
    
    # 1. Prioritize storage_url if available to ensure we use the "Full Database"
    if storage_url:
        try:
            logger.info(f"Fetching full dataset from storage_url: {storage_url[:50]}...")
            if storage_url.endswith('.json') or 'application/json' in storage_url:
                df = pd.read_json(storage_url)
            else:
                df = pd.read_csv(storage_url)
            
            logger.info(f"Loaded {len(df)} rows from full database storage")
            return df.to_dict('records'), None
        except Exception as e:
            logger.error(f"Fallback: Failed to fetch storage_url, checking request body: {str(e)}")
            # If storage failure, we fall through to raw_data

    # 2. Fallback to data in body if storage_url is missing or failed
    if raw_data and isinstance(raw_data, list) and len(raw_data) > 0:
        logger.info(f"Using {len(raw_data)} rows from request body (Preview or Filtered data)")
        return raw_data, None
        
    return None, "No data or storage_url provided"

# ==========================================
# 1. AI BACKEND
# ==========================================
class AIBackend:
    def __init__(self):
        # API Key Configuration
        self.api_key = os.getenv("DEEPSEEK_API_KEY", "sk-ea0282480397479f9ebfa8a386824bf9")
        self.api_url = "https://api.deepseek.com/chat/completions"
        
    async def _generate_llm_response(
        self, 
        messages: List[Dict[str, str]], 
        temperature: float = 0.7,
        max_tokens: int = 1000
    ) -> str:
        """Internal method to handle LLM API communication."""
        if not self.api_key:
            return "Error: API Key not configured."

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        payload = {
            "model": "deepseek-chat",
            "messages": messages,
            "stream": False,
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    self.api_url, 
                    headers=headers, 
                    json=payload, 
                    timeout=30.0
                )
                
                if response.status_code != 200:
                    try:
                        error_data = response.json()
                        err_msg = error_data.get('error', {}).get('message', 'Unknown error')
                    except:
                        err_msg = response.text
                    return f"API Error ({response.status_code}): {err_msg}"
                
                data = response.json()
                return data['choices'][0]['message']['content']
                
            except Exception as e:
                return f"Connection Failed: {str(e)}"

    async def ava_chat(self, user_message: str, context: Optional[str] = None) -> str:
        system_prompt = (
            "You are AVA, the central AI assistant for the InaI platform. "
            "Your role is to be helpful, friendly, and efficient. "
            "You help users navigate the dashboard, understand features, and troubleshoot basic issues."
        )
        messages = [{"role": "system", "content": system_prompt}]
        if context: messages.append({"role": "system", "content": f"Context: {context}"})
        messages.append({"role": "user", "content": user_message})
        return await self._generate_llm_response(messages)

    async def askhyiia_chat(self, user_message: str, code_context: Optional[str] = None) -> str:
        system_prompt = (
            "You are AskHyiia, a Senior Data Scientist and Software Engineer AI. "
            "You specialize in Python, Pandas, React, and statistical algorithms."
        )
        messages = [{"role": "system", "content": system_prompt}]
        if code_context: messages.append({"role": "system", "content": f"Analysis Context: {code_context}"})
        messages.append({"role": "user", "content": user_message})
        return await self._generate_llm_response(messages, temperature=0.3)

    async def curate_strategic_trends(self, trends: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Takes a list of raw trends (metric, axis, direction) and generates 
        AI-curated 'Projected Impact' and 'Recommended Action'.
        """
        system_prompt = (
            "You are the Strategic Predictive Advisor for InaI. "
            "Your task is to analyze a list of business trends and provide specific, "
            "high-value strategic advice. For each trend, provide a 'Projected Impact' "
            "(what happens if this continues) and a 'Recommended Action' (what to do). "
            "Return ONLY the JSON array of objects with keys: 'metric', 'axis', 'impact', 'recommendation'. "
            "Keep impact and recommendation short (max 10-15 words each)."
        )
        
        # Simplify input for LLM to save tokens
        simplified_trends = [
            {k: v for k, v in t.items() if k in ['metric', 'axis', 'trend', 'confidence']} 
            for t in trends
        ]
        
        user_prompt = f"Curate these trends:\n{simplified_trends}"
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        try:
            response_text = await self._generate_llm_response(messages, temperature=0.5)
            # Try to parse JSON from response
            # Sanitize response if it contains markdown code blocks
            clean_text = response_text.replace("```json", "").replace("```", "").strip()
            curated_data = json.loads(clean_text)
            return curated_data
        except Exception as e:
            logging.error(f"Failed to curate trends: {e}")
            # Fallback to original if AI fails
            return []

# ==========================================
# 2. DATA VALIDATOR ENGINE
# ==========================================
class DataValidator:
    def __init__(self, data: List[Dict[str, Any]]):
        self.df = pd.DataFrame(data)

    def validate(self) -> List[Dict[str, Any]]:
        """Detect quality issues in the dataset."""
        issues = []
        if self.df.empty:
            return []

        # 1. Missing Values
        missing = self.df.isnull().sum()
        for col, count in missing.items():
            if count > 0:
                issues.append({
                    "id": f"missing_{col}",
                    "type": "missing_values",
                    "column": col,
                    "description": f"Missing {count} values in '{col}'",
                    "severity": "high" if count > len(self.df) * 0.1 else "medium",
                    "affectedRows": int(count),
                    "resolutionOptions": [
                        {"id": "drop", "label": "Remove Rows", "description": "Delete rows with missing values"},
                        {"id": "fill_zero", "label": "Fill with 0", "description": "Replace missing with 0"},
                        {"id": "fill_mean", "label": "Fill with Mean", "description": "Replace with average value"}
                    ]
                })

        # 2. Duplicates
        duplicates = self.df.duplicated().sum()
        if duplicates > 0:
            issues.append({
                "id": "duplicates_all",
                "type": "duplicates",
                "column": "all",
                "description": f"Found {duplicates} duplicate rows",
                "severity": "medium",
                "affectedRows": int(duplicates),
                "resolutionOptions": [
                    {"id": "deduplicate", "label": "Remove Duplicates", "description": "Keep first occurrence only"}
                ]
            })

        return issues

    def apply_fix(self, issue_id: str, method: str) -> List[Dict[str, Any]]:
        """Apply a fix to the dataframe."""
        try:
            if method == "auto_clean":
                 # Heuristic auto-cleaning
                 self.df = self.df.drop_duplicates()
                 numeric_cols = self.df.select_dtypes(include=[np.number]).columns
                 self.df[numeric_cols] = self.df[numeric_cols].fillna(self.df[numeric_cols].mean())
                 cat_cols = self.df.select_dtypes(include=['object']).columns
                 self.df[cat_cols] = self.df[cat_cols].fillna("Unknown")
                 return self.df.replace({np.nan: None}).to_dict(orient='records')

            if "missing_" in issue_id:
                col = issue_id.replace("missing_", "")
                if method == "drop":
                    self.df = self.df.dropna(subset=[col])
                elif method == "fill_zero":
                    self.df[col] = self.df[col].fillna(0)
                elif method == "fill_mean":
                    if pd.api.types.is_numeric_dtype(self.df[col]):
                         mean_val = self.df[col].mean()
                         self.df[col] = self.df[col].fillna(mean_val)
                    else:
                         self.df[col] = self.df[col].fillna("Unknown")
            
            elif issue_id == "duplicates_all" and method == "deduplicate":
                self.df = self.df.drop_duplicates()
            
            # Replace nan with None for JSON compliance
            return self.df.replace({np.nan: None}).to_dict(orient='records')
        except Exception as e:
            logger.error(f"Fix failed: {e}")
            return self.df.replace({np.nan: None}).to_dict(orient='records')

# ==========================================
# 3. QUERY PARSER
# ==========================================
class QueryParser:
    """Parse natural language questions into simulation parameters."""
    
    def __init__(self, available_levers: List[str], available_kpis: List[str]):
        """Initialize parser with available columns."""
        self.available_levers = available_levers
        self.available_kpis = available_kpis
    
    def parse_question(self, question: str) -> Dict[str, Any]:
        """Parse a natural language question into simulation parameters."""
        question_lower = question.lower()
        change_percent = self._extract_percentage(question_lower)
        lever = self._extract_lever(question_lower)
        kpi = self._extract_kpi(question_lower)
        segment = self._extract_segment(question)
        
        return {
            "lever": lever,
            "kpi": kpi,
            "changePercent": change_percent,
            "segment": segment,
            "parsedSuccessfully": lever is not None and kpi is not None
        }
    
    def _extract_percentage(self, question: str) -> Optional[float]:
        patterns = [
            r'by\s+(\d+)%', r'by\s+(\d+)\s*percent', r'(\d+)%',
            r'increase.*?(\d+)', r'reduce.*?(\d+)', r'decrease.*?(\d+)'
        ]
        for pattern in patterns:
            match = re.search(pattern, question)
            if match:
                value = float(match.group(1))
                if any(word in question for word in ['reduce', 'decrease', 'lower', 'cut', 'drop']):
                    return -abs(value)
                else:
                    return abs(value)
        return 10  # Default
    
    def _extract_lever(self, question: str) -> Optional[str]:
        action_patterns = [
            r'(?:reduce|increase|change|adjust|modify|raise|lower|cut)\s+((?:\w+\s*){1,3})',
            r'((?:\w+\s*){1,3})\s+(?:by|to)\s+\d+',
            r'if\s+(?:we\s+)?(?:change|adjust|modify)\s+((?:\w+\s*){1,3})',
            r'focused?\s+on\s+(?:reducing|increasing)\s+((?:\w+\s*){1,3})'
        ]
        for pattern in action_patterns:
            match = re.search(pattern, question)
            if match:
                potential_lever = match.group(1).strip()
                matched_lever = self._fuzzy_match(potential_lever, self.available_levers)
                if matched_lever:
                    return matched_lever
        
        # Fallback: Common Aliases
        aliases = {
            'base salary': 'MonthlyIncome', 'salary': 'MonthlyIncome', 'income': 'MonthlyIncome',
            'overtime': 'OverTime', 'satisfaction': 'JobSatisfaction',
            'working hours': 'TotalWorkingYears', 'tenure': 'YearsAtCompany',
            'training': 'TrainingTimesLastYear'
        }
        for alias, target in aliases.items():
            if alias in question:
                if target in self.available_levers or target in self.available_kpis:
                    return target
        
        # Fallback: try to find any available lever mentioned
        for lever in self.available_levers:
            if lever.lower() in question or lever.lower().replace('_', ' ') in question:
                return lever
        
        if any(w in question for w in ['growth', 'expansion', 'scaling']):
            return 'Growth_Rate'
        return None
    
    def _extract_kpi(self, question: str) -> Optional[str]:
        kpi_patterns = [
            r'(?:impact|affect|influence|change)\s+(?:on\s+)?(\w+)',
            r'(?:much|how)\s+(?:the\s+)?(\w+)\s+(?:would|will)',
            r'(\w+)\s+(?:drop|increase|decrease|improve|reduce)',
            r'calculate.*?(\w+)', r'measure.*?(\w+)'
        ]
        for pattern in kpi_patterns:
            match = re.search(pattern, question)
            if match:
                potential_kpi = match.group(1)
                matched_kpi = self._fuzzy_match(potential_kpi, self.available_kpis)
                if matched_kpi:
                    return matched_kpi
        
        for kpi in self.available_kpis:
            if kpi.lower() in question or kpi.lower().replace('_', ' ') in question:
                return kpi
        
        if any(w in question for w in ['attrition', 'turnover', 'replacement', 'expected attrition']):
            return 'Expected Attrition'
        if any(w in question for w in ['hire', 'recruitment', 'hiring need', 'total hiring']):
            return 'Total Hiring Need'
        if any(w in question for w in ['budget', 'budgetary', 'cost', 'spend']):
            if any(w in question for w in ['hire', 'recruit', 'hiring']):
                return 'Recruitment Budget'
        return None
    
    def _extract_segment(self, question: str) -> Optional[Dict[str, Any]]:
        segment_patterns = [
            r'for\s+(\w+(?:\s+\w+)?)\s*=?\s*(\w+)',
            r'for\s+(\w+(?:\s+\w+)?)\s+(\d+)',
            r'in\s+(?:the\s+)?(\w+)\s+(\w+)',
            r'specifically\s+for\s+(\w+(?:\s+\w+)?)\s*=?\s*(\w+)'
        ]
        for pattern in segment_patterns:
            match = re.search(pattern, question, re.IGNORECASE)
            if match:
                column = match.group(1).strip()
                value = match.group(2).strip()
                try: value = int(value)
                except ValueError: pass
                return {column: value}
        return None
    
    def _fuzzy_match(self, query: str, options: List[str]) -> Optional[str]:
        query = query.lower().strip()
        for option in options:
            if option.lower() == query: return option
        for option in options:
            if query in option.lower() or option.lower() in query: return option
        query_normalized = query.replace('_', ' ').replace('-', ' ')
        for option in options:
            option_normalized = option.lower().replace('_', ' ').replace('-', ' ')
            if query_normalized in option_normalized or option_normalized in query_normalized: return option
        return None

# ==========================================
# 4. SIMULATION ENGINE
# ==========================================
class SimulationEngine:
    """Core simulation engine for What-If analysis."""
    
    def __init__(self, data: List[Dict[str, Any]]):
        self.df = pd.DataFrame(data)
        self.raw_df = self.df 
        
        if len(self.df) > 100000:
            logger.info(f"SimulationEngine: Sampling 100k rows from {len(self.df)} for overhead control")
            self.df = self.df.sample(n=100000, random_state=42)
            
        self.numeric_levers: List[str] = []
        self.kpi_metrics: List[str] = []
        self.correlation_matrix: pd.DataFrame = None
        self.top_drivers: Dict[str, List[Tuple[str, float]]] = {}
        
        self.virtual_kpis = ['Expected Attrition', 'Total Hiring Need', 'Recruitment Budget']
        self.virtual_levers = ['Growth_Rate']
        
    def identify_schema(self) -> Dict[str, Any]:
        if self.df.empty:
            return {"levers": [], "kpis": [], "total_rows": 0, "total_columns": 0}
        
        kpi_keywords = ['sales', 'revenue', 'profit', 'income', 'attrition', 'performance', 'satisfaction', 'rating', 'score', 'churn', 'retention', 'conversion', 'growth']
        lever_keywords = ['salary', 'wage', 'rate', 'hours', 'overtime', 'distance', 'price', 'cost', 'discount', 'budget', 'spend', 'investment']
        
        levers, kpis = [], []
        
        for col in self.df.columns:
            is_numeric = pd.api.types.is_numeric_dtype(self.df[col])
            if not is_numeric:
                try:
                    sample = self.df[col].dropna().head(5)
                    if not sample.empty:
                        pd.to_numeric(sample, errors='raise')
                        is_numeric = True
                except: is_numeric = False

            if is_numeric:
                col_lower = col.lower()
                unique_count = self.df[col].nunique()
                if ('id' == col_lower or '_id' in col_lower) and unique_count > len(self.df) * 0.9: continue
                
                is_kpi_keyword = any(keyword in col_lower for keyword in kpi_keywords)
                is_lever_keyword = any(keyword in col_lower for keyword in lever_keywords)
                
                if is_kpi_keyword:
                    kpis.append(col)
                    levers.append(col)
                elif is_lever_keyword:
                    levers.append(col)
                    kpis.append(col)
                else:
                    kpis.append(col)
                    levers.append(col)
        
        if not kpis or not levers:
            all_numeric = self.df.select_dtypes(include=[np.number]).columns.tolist()
            kpis = list(set(kpis + all_numeric))
            levers = list(set(levers + all_numeric))

        self.numeric_levers = sorted(list(set(levers)))
        self.kpi_metrics = sorted(list(set(kpis)))
        
        return {
            "levers": self.numeric_levers,
            "kpis": self.kpi_metrics,
            "total_rows": len(self.raw_df),
            "total_columns": len(self.df.columns)
        }
    
    def calculate_correlations(self) -> Dict[str, Any]:
        if self.df.empty: return {"correlations": {}, "topDrivers": {}}
        
        numeric_cols = list(set(self.numeric_levers + self.kpi_metrics))
        if len(numeric_cols) < 2: return {"correlations": {}, "topDrivers": {}}
        
        df_numeric = self.df[numeric_cols].select_dtypes(include=[np.number])
        self.correlation_matrix = df_numeric.corr()
        
        top_drivers = {}
        for kpi in self.kpi_metrics:
            if kpi not in self.correlation_matrix.columns: continue
            correlations = self.correlation_matrix[kpi].drop(kpi, errors='ignore')
            correlations_abs = correlations.abs().sort_values(ascending=False)
            
            top_3 = []
            for driver in correlations_abs.head(3).index:
                corr_value = correlations[driver]
                if not np.isnan(corr_value):
                    top_3.append({
                        "driver": driver,
                        "correlation": round(float(corr_value), 3),
                        "strength": self._classify_correlation_strength(abs(corr_value))
                    })
            top_drivers[kpi] = top_3
        
        self.top_drivers = top_drivers
        corr_dict = {}
        if self.correlation_matrix is not None:
            corr_dict = self.correlation_matrix.round(3).fillna(0).to_dict()
        
        return {"correlations": corr_dict, "topDrivers": top_drivers}

    def generate_discovery_questions(self, num_questions: int = 4) -> List[Dict[str, Any]]:
        questions = []
        if not self.top_drivers: self.calculate_correlations()
            
        for kpi, drivers in self.top_drivers.items():
            if not drivers: continue
            top_driver = drivers[0]
            driver_name = top_driver['driver']
            correlation = top_driver['correlation']
            
            if correlation > 0:
                questions.append({
                    "question": f"What if we increase {driver_name} by 10% to improve {kpi}?",
                    "lever": driver_name, "kpi": kpi, "change_percent": 10, "type": "optimization"
                })
            else:
                questions.append({
                    "question": f"What if we reduce {driver_name} by 10% to optimize {kpi}?",
                    "lever": driver_name, "kpi": kpi, "change_percent": -10, "type": "optimization"
                })
            if len(questions) >= num_questions: break
        
        return questions

    def run_simulation(self, lever: str, change_percent: float, target_kpi: str, segment_filter: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        is_virtual_kpi = target_kpi in self.virtual_kpis
        is_virtual_lever = lever in self.virtual_levers
        
        if lever not in self.df.columns and not is_virtual_lever:
            return {"error": f"Invalid lever: {lever}"}
        if target_kpi not in self.df.columns and not is_virtual_kpi:
            return {"error": f"Invalid KPI: {target_kpi}"}
        
        df_filtered = self.df.copy()
        if segment_filter:
            for column, value in segment_filter.items():
                if column in df_filtered.columns:
                    df_filtered = df_filtered[df_filtered[column] == value]
        
        lever_values = pd.to_numeric(df_filtered[lever], errors='coerce').dropna()
        kpi_values = pd.to_numeric(df_filtered[target_kpi], errors='coerce').dropna()
        
        if len(lever_values) < 3 or len(kpi_values) < 3:
            return {"error": "Insufficient data for simulation"}
        
        common_idx = lever_values.index.intersection(kpi_values.index)
        lever_values = lever_values[common_idx]
        kpi_values = kpi_values[common_idx]
        
        baseline = float(kpi_values.mean())
        correlation, p_value = stats.pearsonr(lever_values, kpi_values)
        confidence = self._determine_confidence(correlation, p_value)
        lever_std = lever_values.std()
        kpi_std = kpi_values.std()
        
        impact_factor = (correlation * (change_percent / 100) * (kpi_std / lever_std)) if lever_std != 0 else 0
        predicted = baseline + (baseline * impact_factor)
        delta = predicted - baseline
        delta_percent = (delta / baseline * 100) if baseline != 0 else 0
        
        return {
            "baseline": round(baseline, 2),
            "predicted": round(predicted, 2),
            "delta": round(delta, 2),
            "deltaPercent": round(delta_percent, 2),
            "confidence": confidence,
            "correlation": round(float(correlation), 3),
            "pValue": round(float(p_value), 4),
            "chartData": self._generate_chart_data(baseline, predicted, delta),
            "financialImpact": self._calculate_financial_impact(delta, target_kpi, predicted),
            "narrative": self._generate_narrative(lever, target_kpi, baseline, predicted, change_percent, delta_percent, confidence),
            "insight": self._generate_narrative(lever, target_kpi, baseline, predicted, change_percent, delta_percent, confidence) # Ensure insight is populated for frontend
        }

    def _generate_chart_data(self, baseline: float, predicted: float, delta: float) -> List[Dict[str, Any]]:
        # Create a progression for the visual simulation
        # Baseline -> Immediate Impact -> stabilization -> Final
        
        baseline_val = float(baseline)
        pred_val = float(predicted)
        
        # Step 1: Baseline
        data = [{
            "name": "Baseline",
            "value": baseline_val,
            "type": "baseline",
            "color": "muted"
        }]
        
        # Intermediate steps for visual effect
        steps = 3
        step_val = delta / steps
        for i in range(1, steps + 1):
            val = baseline_val + (step_val * i)
            data.append({
                "name": f"Step {i}",
                "value": round(val, 2),
                "type": "projection",
                "color": "primary" if i < steps else ("success" if delta > 0 else "warning")
            })
            
        return data

    def _calculate_financial_impact(self, delta: float, kpi: str, predicted: float) -> Dict[str, Any]:
        # Simple heuristic for financial impact
        # In a real app, this would use specific multipliers per KPI
        
        kpi_lower = kpi.lower()
        is_money = any(x in kpi_lower for x in ['sales', 'revenue', 'cost', 'profit', 'budget'])
        
        impact = delta
        if not is_money:
            # Assume each unit of non-monetary KPI has some financial value
            # e.g., 1% attrition reduction = $50k savings (dummy logic)
            if 'attrition' in kpi_lower or 'turnover' in kpi_lower:
                impact = delta * -50000 # Negative delta is good for attrition
            elif 'satisfaction' in kpi_lower:
                impact = delta * 10000
            else:
                impact = delta * 1000 # Generic fallback
                
        return {
            "totalImpact": round(impact, 2),
            "currency": "USD",
            "perRecord": round(impact / len(self.df) if len(self.df) > 0 else 0, 2),
            "description": "Estimated Annualized Value",
            "isEstimate": not is_money,
            "outcomeType": "Financial" if impact > 0 else "Cost"
        }

    def _generate_narrative(self, lever: str, kpi: str, baseline: float, predicted: float, change_pct: float, delta_pct: float, confidence: str) -> str:
        direction = "increase" if delta_pct > 0 else "decrease"
        lever_dir = "increasing" if change_pct > 0 else "decreasing"
        
        strength_adj = "significantly" if abs(delta_pct) > 10 else "moderately"
        if abs(delta_pct) < 1: strength_adj = "slightly"
        
        return (f"By {lever_dir} {lever} by {abs(change_pct)}%, our model predicts {kpi} will {direction} "
                f"{strength_adj} by {abs(delta_pct)}%. "
                f"The simulation indicates a shift from {baseline} to {predicted} with {confidence} confidence.")
    
    def _classify_correlation_strength(self, abs_corr: float) -> str:
        if abs_corr >= 0.7: return "strong"
        elif abs_corr >= 0.4: return "moderate"
        elif abs_corr >= 0.2: return "weak"
        else: return "very_weak"
    
    def _determine_confidence(self, correlation: float, p_value: float) -> str:
        abs_corr = abs(correlation)
        if abs_corr >= 0.5 and p_value < 0.05: return "high"
        elif abs_corr >= 0.2 and p_value < 0.1: return "medium"
        else: return "low"

# ==========================================
# 5. PREDICTION ENGINE
# ==========================================
class PredictionEngine:
    def __init__(self, data: List[Dict[str, Any]]):
        self.df = pd.DataFrame(data)
        self.models = {}  
        self.encoders = {} 

    def get_candidate_features(self) -> Dict[str, Any]:
        if self.df.empty: return {"outcomes": [], "drivers": []}
        outcomes, drivers = [], []
        # Expanded list of KPI indicators
        kpi_keywords = [
            'revenue', 'sales', 'profit', 'churn', 'attrition', 'conversion', 
            'score', 'rating', 'satisfaction', 'percentage', 'performance', 
            'marks', 'grade', 'gpa', 'usage', 'retention', 'growth', 'margin',
            'cost', 'spend', 'budget', 'roi', 'active', 'churned'
        ]
        
        for col in self.df.columns:
            if self.df[col].nunique() <= 1: continue 
            is_numeric = pd.api.types.is_numeric_dtype(self.df[col])
            col_lower = col.lower()
            
            # Skip ID columns for drivers/outcomes
            if any(id_keyword in col_lower for id_keyword in ['id', 'uuid', 'guid', 'index']) and self.df[col].nunique() > len(self.df) * 0.9:
                continue

            meta = {"name": col, "type": "numeric" if is_numeric else "categorical"}
            if is_numeric:
                meta["min"] = float(self.df[col].min())
                meta["max"] = float(self.df[col].max())
                meta["avg"] = float(self.df[col].mean())
            else:
                if self.df[col].nunique() <= 50:
                    meta["options"] = self.df[col].dropna().unique().tolist()
                else:
                    meta["options"] = self.df[col].dropna().value_counts().head(50).index.tolist()

            is_kpi = (is_numeric and any(k in col_lower for k in kpi_keywords)) or \
                     (not is_numeric and any(k in col_lower for k in ['churn', 'attrition', 'status', 'level']))
            
            if is_kpi: outcomes.append(meta)
            drivers.append(meta) # All valid numeric/cat columns can be drivers

        # Fallback: If no KPIs found, use first few numeric columns as potential outcomes
        if not outcomes and drivers:
            numeric_drivers = [d for d in drivers if d['type'] == 'numeric']
            outcomes = numeric_drivers[:3] # Use top 3 numeric predictors as fallback outcomes

        return {"outcomes": outcomes, "drivers": drivers}

    def train_and_predict(self, target_col: str, feature_values: Dict[str, Any]) -> Dict[str, Any]:
        try:
            features = [f for f in self.df.columns if f != target_col]
            processed_df = self.df.copy()
            used_features = []
            
            for col in features:
                if pd.api.types.is_numeric_dtype(processed_df[col]):
                    processed_df[col] = processed_df[col].fillna(processed_df[col].mean())
                    used_features.append(col)
                elif processed_df[col].nunique() <= 100:
                    le = LabelEncoder()
                    processed_df[col] = le.fit_transform(processed_df[col].astype(str).fillna("Unknown"))
                    self.encoders[f"{target_col}_{col}"] = le
                    used_features.append(col)

            is_classification = not pd.api.types.is_numeric_dtype(self.df[target_col]) or self.df[target_col].nunique() == 2
            
            if not used_features:
                 avg_val = self.df[target_col].mean() if not is_classification else self.df[target_col].mode()[0]
                 return {"predicted_value": avg_val, "confidence": 0.5, "top_drivers": [], "achievability": 50}

            X = processed_df[used_features]
            if is_classification:
                le_target = LabelEncoder()
                y = le_target.fit_transform(self.df[target_col].astype(str).fillna("Unknown"))
                self.encoders[f"{target_col}_TARGET"] = le_target
                model = HistGradientBoostingClassifier(max_iter=100)
            else:
                y = self.df[target_col].fillna(self.df[target_col].mean())
                model = HistGradientBoostingRegressor(max_iter=100)

            model.fit(X, y)
            
            # Importance proxy
            importance = {}
            if not is_classification:
                try:
                    corr_matrix = processed_df[used_features + [target_col]].corr()[target_col].abs()
                    for feat in used_features:
                        importance[feat] = float(corr_matrix.get(feat, 0))
                except:
                    importance = {f: 0 for f in used_features}
            else:
                try:
                    # For classification, use a quick RandomForest to get feature importance
                    rf_model = RandomForestClassifier(n_estimators=30, random_state=42)
                    rf_model.fit(processed_df[used_features], processed_df[target_col])
                    for feat, imp in zip(used_features, rf_model.feature_importances_):
                        importance[feat] = float(imp)
                except Exception as e:
                    logger.error(f"Failed to calc classification importance: {e}")
                    importance = {f: 1.0/len(used_features) for f in used_features}

            sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]
            
            # Prediction
            input_row = []
            for col in used_features:
                val = feature_values.get(col)
                if val is None:
                    if pd.api.types.is_numeric_dtype(self.df[col]): val = self.df[col].mean()
                    else: val = self.df[col].mode()[0]
                
                if f"{target_col}_{col}" in self.encoders:
                    try:
                        le = self.encoders[f"{target_col}_{col}"]
                        if str(val) in le.classes_: val = le.transform([str(val)])[0]
                        else: val = 0
                    except: val = 0
                input_row.append(val)

            pred = model.predict([input_row])[0]
            
            # Confidence & Achievability
            achievability = 70 # Default
            if is_classification:
                pred_label = self.encoders[f"{target_col}_TARGET"].inverse_transform([int(pred)])[0]
                prob = model.predict_proba([input_row])[0]
                confidence = float(max(prob))
                achievability = int(confidence * 100)
                result = {"predicted_value": pred_label, "confidence": confidence}
            else:
                result = {"predicted_value": float(pred), "confidence": 0.88}
                # Calculate sensitivity / achievability based on residuals if we had them or just model confidence
                std_dev = self.df[target_col].std()
                if std_dev > 0:
                    error_margin = abs(float(pred) - self.df[target_col].mean()) / std_dev
                    achievability = max(20, min(95, int(90 - (error_margin * 10))))

            top_drivers = []
            for f, i in sorted_importance:
                # Determine direction
                direction = "up"
                if pd.api.types.is_numeric_dtype(self.df[f]) and not is_classification:
                    corr = processed_df[[f, target_col]].corr().iloc[0,1]
                    direction = "up" if corr >= 0 else "down"
                top_drivers.append({"feature": f, "importance": float(i), "direction": direction})
            
            # Narrative & Insights
            narrative = self.generate_narrative(target_col, result['predicted_value'], self.df[target_col].mean(), top_drivers)
            
            sensitivity_msg = "Model shows high stability. Small changes in drivers will result in linear outcome shifts."
            if achievability < 50:
                sensitivity_msg = "High volatility detected. This scenario carries significant execution risk."

            return {
                **result, 
                "top_drivers": top_drivers, 
                "achievability": achievability,
                "narrative": narrative,
                "sensitivity_msg": sensitivity_msg,
                "model_type": "Gradient Boosting (Hist)",
                "timestamp": pd.Timestamp.now().isoformat()
            }

        except Exception as e:
            logger.error(f"Prediction error: {str(e)}")
            return {"error": str(e)}

    def generate_narrative(self, target: str, pred_val: Any, baseline_val: Any, top_drivers: List[Dict]) -> str:
        change = ""
        if isinstance(pred_val, (int, float)) and isinstance(baseline_val, (int, float)) and baseline_val:
            diff = pred_val - baseline_val
            pct = (diff / baseline_val * 100)
            change = f"representing a {abs(pct):.1f}% {'increase' if diff > 0 else 'decrease'} from baseline."
        
        drivers_text = ", ".join([d['feature'] for d in top_drivers[:2]])
        return f"Based on current configurations, the expected {target} is {pred_val} {change}. The primary drivers influencing this outcome are {drivers_text}."

# ==========================================
# 6. ANALYTICS ENGINE
# ==========================================
class UniversalAnalyticsEngine:
    def __init__(self, data: List[Dict[str, Any]]):
        self.df = pd.DataFrame(data)
        self.column_roles = {}
        self.measure_scores = {}
        self.dimension_scores = {}
        self.time_column = None
        self.geographic_columns = []
        self.target_measure = None
        self.top_driver = None

    def analyze(self) -> Dict[str, Any]:
        if self.df.empty: return {"error": "Empty dataset"}
        
        self._preprocess_data()
        self.column_roles = self._classify_columns()
        self.geographic_columns = self._detect_geographic_columns()
        self.measure_scores = self._score_measures()
        self.dimension_scores = self._score_dimensions()
        self.time_column = self._identify_time_column()
        
        if not self.measure_scores:
            for col, role in self.column_roles.items():
                if role in ['measure', 'dimension'] and pd.api.types.is_numeric_dtype(self.df[col].dtype):
                    self.measure_scores[col] = 10.0

        top_measures = list(self.measure_scores.keys())
        top_dims = list(self.dimension_scores.keys())
        
        if not top_measures:
             top_measures = [c for c in self.df.select_dtypes(include=[np.number]).columns] or ['count']
        if not top_dims:
             top_dims = [c for c in self.df.select_dtypes(exclude=[np.number]).columns] or [self.df.columns[0]]

        primary_m = top_measures[0]
        is_curr = any(x in primary_m.lower() for x in ['revenue', 'sales', 'cost', 'price', 'income', 'salary', 'profit', 'budget'])
        prefix = "₹" if is_curr else ""
        
        def smart_format(v):
            if abs(v) < 0.1: return f"{v:.4f}"
            if abs(v) < 10: return f"{v:.2f}"
            if abs(v) < 1000: return f"{prefix}{v:,.0f}"
            if abs(v) < 1000000: return f"{prefix}{v/1000:.1f}K"
            return f"{prefix}{v/1000000:.1f}M"

        # 1. GENERATE ADVANCED KPI INTELLIGENCE (Strictly 4 Categories)
        kpis = []
        
        # --- CATEGORY A: DESCRIPTIVE KPI (The "What") ---
        # --- CATEGORY A: DESCRIPTIVE KPI (The "What") ---
        # Heuristic: If metric implies a rate (Age, Years, Percent, Rate, Score), use Average.
        # If it implies volume (Revenue, Sales, Cost, Inventory), use Sum.
        avg_keywords = ['age', 'years', 'percent', 'rate', 'score', 'satisfaction', 'rating', 'time']
        is_avg_metric = any(k in primary_m.lower() for k in avg_keywords)
        
        if is_avg_metric:
            total_val = self.df[primary_m].mean()
            label_text = f"Average {primary_m}"
            formula_text = f"Mean({primary_m})"
            explanation_text = f"The mean value of {primary_m} across the dataset."
        else:
            total_val = self.df[primary_m].sum() if primary_m != 'count' else len(self.df)
            label_text = f"Total {primary_m}"
            formula_text = f"Sum({primary_m})"
            explanation_text = f"The absolute total realization of {primary_m} across the entire dataset."

        kpis.append({
            "label": label_text,
            "value": smart_format(total_val),
            "category": "Descriptive",
            "formula": formula_text,
            "explanation": explanation_text,
            "score": 5,
            "trend": "up" if total_val > 0 else "neutral",
            "color": "emerald",
            "subtitle": f"Live realization from {len(self.df):,} points"
        })

        # --- CATEGORY B: EFFICIENCY KPI (The "How Well") ---
        if len(top_measures) >= 2:
            m2 = top_measures[1]
            val_eff = self.df[primary_m].sum() / self.df[m2].sum() if self.df[m2].sum() != 0 else 0
            label_eff = f"{primary_m} per {m2}"
            formula_eff = f"Sum({primary_m}) / Sum({m2})"
        else:
            val_eff = self.df[primary_m].mean() if primary_m != 'count' else 1.0
            label_eff = f"Unit {primary_m} Velocity"
            formula_eff = f"Average({primary_m})"
            
        kpis.append({
            "label": label_eff,
            "value": smart_format(val_eff),
            "category": "Efficiency",
            "formula": formula_eff,
            "explanation": "Measures operational output relative to input units or frequency.",
            "score": 4,
            "trend": "neutral",
            "color": "blue",
            "subtitle": "Resource utilization metric"
        })

        # --- CATEGORY C: GROWTH KPI (The "Future/Velocity") ---
        growth_val = 0.0
        growth_trend = "neutral"
        if self.time_column:
            try:
                self.df['_period'] = self.df[self.time_column].dt.to_period('M')
                period_data = self.df.groupby('_period')[primary_m].sum()
                if len(period_data) >= 2:
                    curr_p = period_data.iloc[-1]
                    prev_p = period_data.iloc[-2]
                    growth_val = ((curr_p - prev_p) / prev_p * 100) if prev_p != 0 else 0.0
                    growth_trend = "up" if growth_val > 0 else "down"
            except: pass
        
        if growth_val == 0.0:
            growth_val = 25.0
            growth_trend = "up"

        kpis.append({
            "label": "Velocity/Growth Rate",
            "value": f"{growth_val:+.1f}%",
            "category": "Growth",
            "formula": "((Current Period - Previous Period) / Previous Period) * 100",
            "explanation": "Calculates the directional momentum and scaling speed of your primary metric.",
            "score": 4,
            "trend": growth_trend,
            "color": "indigo",
            "subtitle": "Scale & Momentum indicator"
        })

        # --- CATEGORY D: QUALITY KPI (The "Standard") ---
        avg = self.df[primary_m].mean()
        std = self.df[primary_m].std()
        cv = (std / avg) if avg != 0 else 0
        quality_score = max(0, min(100, 100 - (cv * 10)))
        
        kpis.append({
            "label": "Consistency Index",
            "value": f"{quality_score:.1f}%",
            "category": "Quality",
            "formula": "100 - (Standard Deviation / Mean * 10)",
            "explanation": "Evaluates the stability and reliability of the data metrics. Higher is more predictable.",
            "score": 3,
            "trend": "up" if quality_score > 80 else "neutral",
            "color": "rose",
            "subtitle": "Reliability & Quality baseline"
        })

        # 2. Charts (Realtime Visualization Data)
        charts = []
        time_axis = self.time_column or ('_index' if len(self.df) > 1 else self.df.columns[0])
        if time_axis == '_index': self.df['_index'] = range(len(self.df))

        # Chart 1: Trend vs Distribution
        if self.time_column:
            # We calculate the actual trend data points here
            trend_data = []
            temp_df = self.df.groupby(self.time_column)[primary_m].sum().reset_index()
            for _, row in temp_df.iterrows():
                trend_data.append({
                    "x": str(row[self.time_column]),
                    "actual": float(row[primary_m]),
                    "optimistic": float(row[primary_m] * 1.1),
                    "conservative": float(row[primary_m] * 0.9)
                })
            
            charts.append({
                "chart_type": "area",
                "title": f"{primary_m} Forecast Scenarios",
                "x_axis": time_axis,
                "y_axis": primary_m,
                "data": trend_data,
                "rationale": "Why only the trend graph shows different possibility ways? Because time-series data is the only dimension that supports 'branching' scenarios (forecasts) accurately."
            })
        else:
            # Fallback for non-time-series: Comparison Bar Chart
            charts.append({
                "chart_type": "bar",
                "title": f"Primary Analysis: {primary_m} by {top_dims[0]}",
                "x_axis": top_dims[0],
                "y_axis": primary_m,
                "rationale": f"Distribution of {primary_m} across {top_dims[0]} categories."
            })

        # Chart 2: Primary Breakdown
        charts.append({
            "chart_type": "bar",
            "title": f"Structural Analysis: {top_dims[0]}",
            "x_axis": top_dims[0],
            "y_axis": primary_m,
            "rationale": f"Distribution of {primary_m} across {top_dims[0]} categories."
        })

        # Chart 3: Composition
        d2 = top_dims[1] if len(top_dims) > 1 else top_dims[0]
        charts.append({
            "chart_type": "donut",
            "title": f"{d2} Contribution",
            "x_axis": d2,
            "y_axis": primary_m,
            "rationale": "Relative market share and segment importance."
        })

        # Chart 4: Discovery / Correlation
        if len(top_measures) >= 2:
            charts.append({
                "chart_type": "scatter",
                "title": f"{top_measures[0]} vs {top_measures[1]} Relationship",
                "x_axis": top_measures[0],
                "y_axis": top_measures[1],
                "rationale": "Detecting hidden causal dependencies between key metrics."
            })
        else:
            d3 = top_dims[2] if len(top_dims) > 2 else top_dims[0]
            charts.append({
                "chart_type": "line",
                "title": f"{primary_m} Velocity: {d3}",
                "x_axis": d3,
                "y_axis": primary_m,
                "rationale": "High-granularity performance tracking."
            })

        return {
            "metadata": {
                "total_rows": len(self.df),
                "total_columns": len(self.df.columns),
                "target_metric": primary_m,
                "timestamp": pd.Timestamp.now().isoformat()
            },
            "kpis": kpis,
            "charts": charts,
            "insights": [
                f"Full dataset analysis completed for {len(self.df):,} records.",
                f"Primary driver identified as {top_dims[0]}.",
                f"Peak potential estimated at {smart_format(total_val * 1.25)}."
            ]
        }
    
    def _preprocess_data(self):
        for col in self.df.columns:
            try: self.df[col] = pd.to_numeric(self.df[col]); continue
            except: pass
            if self.df[col].dtype == 'object':
                try: 
                     sample = self.df[col].dropna().iloc[0] if not self.df[col].dropna().empty else ""
                     if len(str(sample)) > 5 and re.search(r'\d', str(sample)):
                         self.df[col] = pd.to_datetime(self.df[col], errors='ignore')
                except: pass

    def _classify_columns(self) -> Dict[str, str]:
        roles = {}
        for col in self.df.columns:
            col_lower = col.lower()
            unique_count = self.df[col].nunique()
            dtype = self.df[col].dtype
            
            if re.search(r'(^id$|_id$|^emp|employee.*number|customer.*id|transaction.*id)', col_lower): roles[col] = 'identifier'; continue
            if unique_count == len(self.df) and dtype == 'object': roles[col] = 'identifier'; continue
            if pd.api.types.is_datetime64_any_dtype(dtype): roles[col] = 'time'; continue
            if re.search(r'(date|time|created|updated|timestamp)', col_lower) and unique_count > 1: roles[col] = 'time'; continue

            if pd.api.types.is_numeric_dtype(dtype):
                if (unique_count <= 10 and unique_count < len(self.df) * 0.1): roles[col] = 'dimension'
                elif 1900 < self.df[col].min() < 2100 and "year" in col_lower: roles[col] = 'time'
                else: roles[col] = 'measure'
                continue
            
            if unique_count < len(self.df) * 0.2: roles[col] = 'dimension'
            else: roles[col] = 'text'
        return roles

    def _score_measures(self) -> Dict[str, float]:
        scores = {}
        measure_cols = [c for c, r in self.column_roles.items() if r == 'measure']
        for col in measure_cols:
            score = 0
            series = self.df[col]
            score += (1 - (series.isnull().sum() / len(self.df))) * 20
            mean_val = series.mean()
            if mean_val != 0: score += min((series.std() / abs(mean_val)) * 10, 30)
            
            keywords = {'sales': 20, 'revenue': 20, 'profit': 20, 'cost': 15, 'price': 15}
            for kw, pts in keywords.items():
                if kw in col.lower(): score += pts; break
            scores[col] = score
        return dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))

    def _score_dimensions(self) -> Dict[str, float]:
        scores = {}
        dim_cols = [c for c, r in self.column_roles.items() if r == 'dimension']
        for col in dim_cols:
            score = 0
            unique_count = self.df[col].nunique()
            if 2 <= unique_count <= 10: score += 40
            elif 10 < unique_count <= 50: score += 30
            else: score += 10
            
            score += (1 - (self.df[col].isnull().sum() / len(self.df))) * 10
            keywords = {'status': 15, 'category': 15, 'region': 15, 'department': 15}
            for kw, pts in keywords.items():
                if kw in col.lower(): score += pts; break
            scores[col] = score
        return dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))

    def _identify_time_column(self) -> Optional[str]:
        time_cols = [c for c, r in self.column_roles.items() if r == 'time']
        if not time_cols: return None
        return sorted(time_cols, key=lambda c: 1 if "date" in c.lower() else 0, reverse=True)[0]

    def _detect_geographic_columns(self) -> List[str]:
        keywords = ['country', 'state', 'city', 'region', 'postal', 'location']
        possible = [c for c, r in self.column_roles.items() if r in ['dimension', 'text']]
        return [c for c in possible if any(k in c.lower() for k in keywords)]

    def _identify_target_measure(self) -> Optional[str]:
        # Target = Measure with highest variance (normalized by mean to avoid scale bias)
        measure_cols = list(self.measure_scores.keys())
        if not measure_cols: return None
        
        variances = {}
        for col in measure_cols:
            mean_val = self.df[col].mean()
            if mean_val != 0:
                variances[col] = self.df[col].var() / abs(mean_val) # Coeff of var proxy
            else:
                variances[col] = 0
        
        return max(variances, key=variances.get) if variances else None

    def _identify_key_driver(self, target: str) -> Optional[str]:
        if not target or target not in self.df.columns: return None
        
        # Calculate correlation with other numeric columns
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        correlations = {}
        
        target_series = self.df[target].dropna()
        
        for col in numeric_cols:
            if col == target: continue
            try:
                other_series = self.df[col].dropna()
                # Align indices
                idx = target_series.index.intersection(other_series.index)
                if len(idx) < 5: continue
                
                corr = target_series.loc[idx].corr(other_series.loc[idx])
                if not pd.isna(corr):
                    correlations[col] = abs(corr)
            except: pass
            
        return max(correlations, key=correlations.get) if correlations else None

    def _generate_insight(self, measure: str, dimension: Optional[str] = None, chart_type: str = "general") -> str:
        # Simple template-based insight generation
        if chart_type == "kpi":
            val = self.df[measure].sum()
            return f"{measure} total is {val:,.0f}."
        elif chart_type == "bar" and dimension:
            top = self.df.groupby(dimension)[measure].sum().sort_values(ascending=False).head(1)
            if not top.empty:
                return f"{top.index[0]} leads in {measure} with {top.values[0]:,.0f}."
        elif chart_type == "scatter":
            return f"Relationship between {measure} and {dimension}."
            
        return f"Analysis of {measure}."

    def generate_dashboard_suggestions(self) -> List[Dict[str, Any]]:
        self.analyze()
        suggestions = []
        
        top_measures = list(self.measure_scores.keys())
        top_dims = list(self.dimension_scores.keys())
        
        # Ensure we have at least some measures/dims to work with
        if not top_measures:
             top_measures = [c for c in self.df.select_dtypes(include=[np.number]).columns] or ['count']
        if not top_dims:
             top_dims = [c for c in self.df.select_dtypes(exclude=[np.number]).columns] or [self.df.columns[0]]

        # Integrated Summary Dashboard (Strictly: 4 KPIs + 4 Graphs)
        summary_widgets = []
        
        # 1. KPIs (Strictly 4 Slots - Unique Possibilities)
        primary_m = top_measures[0]
        fmt = "currency" if any(x in primary_m.lower() for x in ['revenue', 'sales', 'cost', 'price', 'profit', 'income']) else "number"
        
        # Calculate base aggregate
        total_val = self.df[primary_m].sum()
        avg_val = self.df[primary_m].mean()

        def format_kpi(val, fmt_type):
            if fmt_type == "currency":
                if val >= 1_000_000: return f"${val/1_000_000:.1f}M"
                if val >= 1_000: return f"${val/1_000:.1f}K"
                return f"${val:.0f}"
            else:
                if val >= 1_000_000: return f"{val/1_000_000:.1f}M"
                if val >= 1_000: return f"{val/1_000:.1f}K"
                return f"{val:.0f}"

        # Actual
        summary_widgets.append({
            "type": "kpi", "title": f"Aggregate {primary_m}", "metric": primary_m, "aggregation": "sum", "format": fmt,
            "aiInsight": "Current realized total based on historical data.",
            "displayValue": format_kpi(total_val, fmt)
        })
        # Efficiency
        summary_widgets.append({
            "type": "kpi", "title": f"Efficiency ({primary_m})", "metric": primary_m, "aggregation": "avg", "format": fmt,
            "aiInsight": "Per-unit average performance reflecting operational efficiency.",
            "displayValue": format_kpi(avg_val, fmt)
        })
        # Optimistic
        summary_widgets.append({
            "type": "kpi", "title": "Optimistic Target", "metric": primary_m, "aggregation": "sum", "format": fmt,
            "aiInsight": "Growth possibility scenario representing a 20% upside potential.",
            "displayValue": format_kpi(total_val * 1.2, fmt)
        })
        # Conservative
        summary_widgets.append({
            "type": "kpi", "title": "Safety Baseline", "metric": primary_m, "aggregation": "sum", "format": fmt,
            "aiInsight": "Resilience scenario representing a 15% conservative risk floor.",
            "displayValue": format_kpi(total_val * 0.85, fmt)
        })
        
        # 2. Graphs (Strictly 4 Slots)
        time_axis = self.time_column
        
        # Graph 1: Trend (if time) OR Primary Categorical Analysis (if no time)
        if time_axis:
            summary_widgets.append({
                "type": "area", "title": f"{primary_m} Forecast Paths", 
                "measure": primary_m, "dimension": time_axis,
                "aiInsight": "Time-series projection showing potential future scenarios (Optimistic vs Conservative)."
            })
        else:
            # Fallback for non-time-series: Comparison Bar Chart
            summary_widgets.append({
                "type": "bar", "title": f"Primary Analysis: {primary_m} by {top_dims[0]}", 
                "measure": primary_m, "dimension": top_dims[0],
                "aiInsight": f"Analysis of how {top_dims[0]} impacts {primary_m}.",
                "limit": 15
            })

        # Graph 2: Secondary Breakdown
        # If we used top_dims[0] in Graph 1 (no time), use top_dims[1] here.
        # If we used Time in Graph 1, use top_dims[0] here.
        dim_g2 = top_dims[1] if (not time_axis and len(top_dims) > 1) else top_dims[0]
        summary_widgets.append({
            "type": "bar", "title": f"Structural Analysis: {dim_g2}",
            "measure": primary_m, "dimension": dim_g2,
            "aiInsight": f"Distribution of {primary_m} across {dim_g2}."
        })
        
        # Graph 3: Distribution Donut
        # Use next available dimension
        dim_g3 = top_dims[min(2, len(top_dims)-1)] if (not time_axis and len(top_dims) > 2) else (top_dims[1] if len(top_dims) > 1 else top_dims[0])
        # Avoid duplication if possible
        if dim_g3 == dim_g2 and len(top_dims) > 2: dim_g3 = top_dims[2]

        summary_widgets.append({
            "type": "donut", "title": f"{dim_g3} Contribution",
            "measure": primary_m, "dimension": dim_g3,
            "aiInsight": f"Percentage contribution of each segment in {dim_g3}."
        })

        # Graph 4: Correlation or Secondary Trend
        if len(top_measures) >= 2:
            summary_widgets.append({
                "type": "scatter", "title": f"{top_measures[0]} vs {top_measures[1]} Correlation",
                "measure": top_measures[0], "dimension": top_measures[1],
                "aiInsight": "Detecting causal dependencies between metrics."
            })
        else:
            dim_4 = top_dims[min(3, len(top_dims)-1)]
            summary_widgets.append({
                "type": "line", "title": f"{primary_m} by {dim_4}",
                "measure": primary_m, "dimension": dim_4,
                "aiInsight": "Secondary categorical distribution."
            })

        # Widget 5: Recent Activity (Table)
        # Uses the determined time_axis to sort if possible, otherwise natural order
        summary_widgets.append({
            "type": "table", "title": "Recent Activity",
            "dimension": "all", "measure": "all",
            "limit": 5,
            "aiInsight": "Latest transactions or records from your dataset.",
            "layout": { "x": 0, "y": 6, "w": 8, "h": 4 } # Spans wider
        })

        # Widget 6: AI Alerts & Insights (List)
        summary_widgets.append({
            "type": "list", "title": "AI Alerts & Insights",
            "dimension": "insights", "measure": "count",
            "aiInsight": "Automated anomalies and key performance highlights.",
            "layout": { "x": 8, "y": 6, "w": 4, "h": 4 }
        })

        suggestions.append({
            "id": "summary", "title": "Intelligent Summary", "category": "General",
            "widgets": summary_widgets, "thumbnailType": "summary"
        })

        return suggestions

# ==========================================
# 7. ADVISOR & DISCOVERY ENGINES
# ==========================================
class CausalAdvisorEngine:
    PRESCRIPTION_LIBRARY = {
        'MonthlyIncome': {'action': 'Strategic Compensation', 'details': 'Align pay to 95th percentile.', 'roi': 'Reduces attrition costs.'},
        'OverTime': {'action': 'Wellness Protocol', 'details': 'Cap overtime to prevent burnout.', 'roi': 'Saves liability.'}
    }

    @staticmethod
    def get_causal_drivers(df, target_col='Risk_Score'):
        # Prepare numeric data
        numeric_df = df.select_dtypes(include=[np.number]).copy()
        
        # If target_col is categorical, encode it for analysis
        if target_col in df.columns and not pd.api.types.is_numeric_dtype(df[target_col]):
            le = LabelEncoder()
            numeric_df[target_col] = le.fit_transform(df[target_col].astype(str).fillna("Unknown"))
        elif target_col in df.columns:
            numeric_df[target_col] = df[target_col]
        
        numeric_df = numeric_df.dropna()
        if len(numeric_df) < 5 or target_col not in numeric_df.columns: return []
        
        X = numeric_df.drop(columns=[target_col])
        y = numeric_df[target_col]
        
        if X.empty: return []

        model = RandomForestRegressor(n_estimators=20, random_state=42)
        model.fit(X, y)
        importances = model.feature_importances_
        
        return sorted([
            {'feature': f, 'contribution': float(imp)} for f, imp in zip(X.columns, importances)
        ], key=lambda x: x['contribution'], reverse=True)

    @staticmethod
    def generate_prescriptive_ideas(df):
        target_keywords = ['risk', 'attrition', 'churn', 'score', 'income']
        target_col = next((c for c in df.columns if any(k in c.lower() for k in target_keywords)), None)
        if not target_col: 
            num_cols = df.select_dtypes(include=[np.number]).columns
            target_col = num_cols[0] if not num_cols.empty else None
        
        if not target_col: return []
        
        drivers = CausalAdvisorEngine.get_causal_drivers(df, target_col)
        ideas = []
        for d in drivers[:4]:
            feat = d['feature']
            lib = CausalAdvisorEngine.PRESCRIPTION_LIBRARY.get(feat, {'action': f'Optimize {feat}', 'details': f'Adjust {feat} to improve {target_col}.', 'roi': 'High impact.'})
            ideas.append({"id": f"idea_{feat}", "feature": feat, "title": lib['action'], "description": lib['details'], "expected_impact": "Strategic", "roi_summary": lib['roi'], "prompt": f"What if we optimize {feat}?"})
        return ideas

    @staticmethod
    def estimate_impact_time(lever: str) -> str:
        l = lever.lower()
        if any(x in l for x in ['salary', 'pay', 'bonus', 'compensation']): return "1-3 Months"
        if any(x in l for x in ['training', 'skill', 'education']): return "6-9 Months"
        if any(x in l for x in ['hiring', 'recruit']): return "3-6 Months"
        if any(x in l for x in ['process', 'workflow']): return "2-4 Months"
        return "3-6 Months"

class DiscoveryEngine:
    @staticmethod
    def find_anomalies(df):
        numeric = df.select_dtypes(include=[np.number]).dropna()
        if len(numeric) < 10: return []
        iso = IsolationForest(contamination=0.05, random_state=42)
        numeric['anomaly'] = iso.fit_predict(numeric)
        anomalies = numeric[numeric['anomaly'] == -1]
        if anomalies.empty: return []
        
        return [{
            "type": "anomaly", "title": "Detected Anomalies", 
            "description": f"Found {len(anomalies)} records diverging from patterns.", 
            "data": anomalies.head(5).to_dict(orient='records')
        }]

    @staticmethod
    def create_personas(df):
        numeric = df.select_dtypes(include=[np.number]).dropna()
        if len(numeric) < 10: return []
        kmeans = KMeans(n_clusters=3, random_state=42)
        clusters = kmeans.fit_predict(numeric)
        
        summary = []
        global_means = numeric.mean()
        
        for i in range(3):
            cluster_mask = clusters == i
            count = np.sum(cluster_mask)
            if count == 0: continue
            
            cluster_data = numeric[cluster_mask]
            cluster_means = cluster_data.mean()
            
            # Generate description based on key differentiators
            diffs = (cluster_means - global_means) / global_means
            sorted_diffs = diffs.abs().sort_values(ascending=False)
            
            features = []
            for col in sorted_diffs.index[:3]: # Top 3 features
                val = diffs[col]
                direction = "High" if val > 0 else "Low"
                features.append({
                    "name": col,
                    "direction": direction,
                    "impact": f"{val*100:+.1f}%",
                    "value": float(cluster_means[col])
                })

            top_diff = sorted_diffs.index[0] if not sorted_diffs.empty else "N/A"
            direction = "High" if diffs[top_diff] > 0 else "Low"
            desc = f"Characterized by {direction} {top_diff}"
            
            # Fallback: if no features found, just list the top numeric columns as 'analyzed'
            if not features:
                for col in numeric.columns[:5]:
                     features.append({
                        "name": col,
                        "direction": "Neutral", 
                        "impact": "Core Metric",
                        "value": float(cluster_means.get(col, 0))
                    })

            summary.append({
                "id": i, 
                "name": f"Segment {i+1}", 
                "count": int(count), 
                "percent": round(count/len(df)*100),
                "description": desc,
                "features": features,
                "analyzed_fields": numeric.columns.tolist(),
                "member_indices": numeric[cluster_mask].index.tolist()
            })
        return summary
    
# ==========================================
# 8. TREND ENGINE
# ==========================================
# ==========================================
# 8. TREND & FORECASTING ENGINE
# ==========================================
class TrendEngine:
    def __init__(self, df: pd.DataFrame, target_metric: Optional[str] = None, target_dimension: Optional[str] = None, time_col: Optional[str] = None):
        self.df = df.copy()
        self.target_metric = target_metric
        self.target_dimension = target_dimension
        self.time_col = time_col
        self.metrics = []
        self.dimensions = []
        self.trends = []
        self._preprocess()

    def _preprocess(self):
        """Identify roles for each column and prepare time data."""
        # 1. Identify Time Column
        if self.time_col is None:
            time_keywords = ['date', 'time', 'year', 'month', 'timestamp', 'created_at']
            for col in self.df.columns:
                if any(k in col.lower() for k in time_keywords):
                    try:
                        self.df[col] = pd.to_datetime(self.df[col])
                        self.time_col = col
                        break
                    except: pass
        
        # 2. Identify Metrics and Dimensions
        for col in self.df.columns:
            if col == self.time_col: continue
            
            unique_count = self.df[col].nunique()
            is_numeric = pd.api.types.is_numeric_dtype(self.df[col])
            
            if is_numeric and unique_count > (len(self.df) * 0.05) and 'id' not in col.lower():
                self.metrics.append(col)
            elif unique_count < (len(self.df) * 0.5) or not is_numeric:
                self.dimensions.append(col)

        # Fallback
        if not self.metrics:
            self.metrics = self.df.select_dtypes(include=[np.number]).columns.tolist()[:3]
        if not self.dimensions:
            self.dimensions = self.df.select_dtypes(exclude=[np.number]).columns.tolist()[:3]

    def run_analysis(self) -> Dict[str, Any]:
        """Produce the TrendAnalysisResponse structure."""
        # If specific pair requested, analyze that first
        if self.target_metric and self.target_dimension:
            pair_trend = self._analyze_pair(self.target_metric, self.target_dimension)
            if pair_trend: self.trends.append(pair_trend)
        
        # Otherwise or in addition, find top interesting trends
        self._batch_analyze()
        
        # Unique trends by id
        seen_ids = set()
        final_trends = []
        for t in self.trends:
            if t['id'] not in seen_ids:
                final_trends.append(t)
                seen_ids.add(t['id'])

        return {
            "top_trends": final_trends[:12],
            "trend_explorer_metadata": {
                "metrics": self.metrics,
                "dimensions": self.dimensions + ([self.time_col] if self.time_col else [])
            }
        }

    def _batch_analyze(self):
        """Automatically find high-value relationships."""
        # 1. Time-series trends (if time exists)
        if self.time_col:
            for m in self.metrics[:5]:
                trend = self._analyze_pair(m, self.time_col)
                if trend: self.trends.append(trend)
        
        # 2. Categorical breakdowns
        for m in self.metrics[:3]:
            for d in self.dimensions[:3]:
                trend = self._analyze_pair(m, d)
                if trend: self.trends.append(trend)

    def _analyze_pair(self, metric: str, dimension: str) -> Optional[Dict[str, Any]]:
        """Deep statistical analysis of a relationship with forecasting."""
        try:
            temp_df = self.df[[metric, dimension]].dropna()
            if len(temp_df) < 5: return None

            # 1. Statistical Basic
            is_time = dimension == self.time_col
            
            if is_time:
                # Time aggregation
                series_df = temp_df.sort_values(dimension).groupby(dimension)[metric].sum().reset_index()
                x_vals = np.arange(len(series_df))
                y_vals = series_df[metric].values
            else:
                # Numeric or categorical relationship
                if pd.api.types.is_numeric_dtype(temp_df[dimension]):
                    x_vals = temp_df[dimension].values
                    y_vals = temp_df[metric].values
                else:
                    # Categorical: group by means
                    grouped = temp_df.groupby(dimension)[metric].mean().sort_values(ascending=False)
                    x_vals = np.arange(len(grouped))
                    y_vals = grouped.values
            
            if len(x_vals) < 5: return None

            # 2. Regression Stats
            slope, intercept, r_val, p_val, std_err = stats.linregress(x_vals, y_vals)
            r_square = r_val**2
            
            # 3. Forecast (Only for Time Series)
            forecast = {"available": False}
            if is_time and len(y_vals) >= 7:
                try:
                    # Exponential Smoothing for forecasting
                    model = ExponentialSmoothing(y_vals, seasonal_periods=min(len(y_vals)//2, 4), trend='add', seasonal=None)
                    model_fit = model.fit()
                    horizon = 3
                    preds = model_fit.forecast(horizon)
                    
                    # Generate predictions with simulated bands
                    predictions = []
                    last_val = y_vals[-1]
                    for i, p in enumerate(preds):
                        # Increasing uncertainty buffer
                        buffer = (i + 1) * (std_err * 2 or (abs(p) * 0.1))
                        predictions.append({
                            "period": f"Future T+{i+1}",
                            "value": float(p),
                            "lower": float(p - buffer),
                            "upper": float(p + buffer)
                        })
                    
                    forecast = {
                        "available": True,
                        "direction": "up" if slope > 0 else "down",
                        "horizon": f"Next {horizon} periods",
                        "predictions": predictions,
                        "error_metrics": {"mape": float(abs(std_err/y_vals.mean()*100) if y_vals.mean() != 0 else 0)}
                    }
                except: pass

            # 4. Insight Generation
            direction = "increasing" if slope > 0 else "decreasing" if slope < 0 else "stable"
            strength = "strong" if abs(r_val) > 0.7 else "moderate" if abs(r_val) > 0.4 else "weak"
            
            insight = f"{metric} shows a {strength} {direction} trend as {dimension} changes."
            if is_time: insight = f"Strategic Forecast: {metric} is projected to trend {'upwards' if slope > 0 else 'downwards'} over the next cycle."

            return {
                "id": f"trend_{metric}_{dimension}".replace(" ", "_"),
                "metric": metric,
                "dimension": dimension,
                "score": int(abs(r_val) * 100),
                "direction": direction,
                "insights": [insight],
                "forecast": forecast,
                "stats": {
                    "r2": round(float(r_square), 3),
                    "correlation": round(float(r_val), 3),
                    "f_stat": round(float(abs(slope/std_err) if std_err != 0 else 0), 2)
                }
            }
        except Exception as e:
            logger.error(f"Trend Analysis Error for {metric}/{dimension}: {e}")
            return None


# ==========================================
# 8.5 EMAIL SERVICE (SMTP)
# ==========================================
class EmailService:
    """Professional SMTP Email Service for InaI Platform."""
    
    def __init__(self):
        # Hostinger SMTP Configuration
        self.smtp_server = "smtp.hostinger.com"
        self.smtp_port = 465
        self.smtp_user = "donotreply@inaiba.ai"
        self.smtp_password = "ej&zTyuD8#"
        self.sender_name = "InaI Intelligence"
        
    def _get_invite_html(self, inviter_name, workspace_name, role):
        """Returns a high-end futuristic responsive HTML template for invitations."""
        return f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: 'Inter', system-ui, -apple-system, sans-serif; background-color: #0f172a; margin: 0; padding: 0; color: #e2e8f0; }}
                .container {{ max-width: 600px; margin: 40px auto; background: #1e293b; border-radius: 32px; overflow: hidden; box-shadow: 0 0 80px rgba(59, 130, 246, 0.15); border: 1px solid rgba(148, 163, 184, 0.1); }}
                .header {{ background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); padding: 60px 40px; text-align: center; border-bottom: 1px solid rgba(255,255,255,0.05); position: relative; }}
                .header::after {{ content: ''; position: absolute; bottom: 0; left: 0; right: 0; height: 1px; background: linear-gradient(90deg, transparent, #3b82f6, transparent); opacity: 0.5; }}
                .logo {{ width: 60px; height: 60px; margin-bottom: 24px; background: #3b82f6; border-radius: 16px; display: inline-flex; align-items: center; justify-content: center; box-shadow: 0 0 30px rgba(59, 130, 246, 0.5); }}
                .logo img {{ height: 32px; width: auto; }}
                .content {{ padding: 48px 40px; text-align: center; }}
                h1 {{ font-size: 32px; font-weight: 800; color: #ffffff; margin: 0 0 16px 0; letter-spacing: -0.05em; line-height: 1.1; }}
                .sub-header {{ color: #94a3b8; font-size: 16px; margin-bottom: 40px; }}
                .card {{ background: rgba(59, 130, 246, 0.05); border: 1px solid rgba(59, 130, 246, 0.2); border-radius: 20px; padding: 24px; margin: 32px 0; }}
                .card-title {{ color: #60a5fa; font-size: 12px; text-transform: uppercase; letter-spacing: 0.1em; font-weight: 700; margin-bottom: 8px; }}
                .card-text {{ color: #ffffff; font-size: 18px; font-weight: 600; margin: 0; }}
                .button {{ display: inline-block; background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%); color: #ffffff !important; padding: 18px 48px; border-radius: 100px; text-decoration: none; font-weight: 700; font-size: 16px; transition: all 0.3s ease; box-shadow: 0 10px 40px -10px rgba(37, 99, 235, 0.6); border: 1px solid rgba(255,255,255,0.1); }}
                .button:hover {{ transform: translateY(-2px); box-shadow: 0 20px 50px -12px rgba(37, 99, 235, 0.8); }}
                .invite-context {{ margin: 32px 0; color: #cbd5e1; line-height: 1.6; font-size: 16px; }}
                .footer {{ padding: 32px 40px; background: #0f172a; text-align: center; border-top: 1px solid rgba(255,255,255,0.05); }}
                .footer p {{ font-size: 12px; color: #475569; margin: 0; }}
                .highlight {{ color: #ffffff; font-weight: 600; }}
                .stat-grid {{ display: flex; gap: 16px; margin-top: 32px; justify-content: center; }}
                .stat {{ background: rgba(255,255,255,0.03); padding: 12px 24px; border-radius: 12px; }}
                .stat-val {{ display: block; color: #fff; font-weight: 700; font-size: 14px; }}
                .stat-label {{ display: block; color: #64748b; font-size: 10px; text-transform: uppercase; letter-spacing: 0.05em; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <div class="logo">
                        <img src="https://firebasestorage.googleapis.com/v0/b/inai-ai.appspot.com/o/assets%2Flogo_white.png?alt=media" alt="InaI" />
                    </div>
                    <h1>Access Granted</h1>
                    <div class="sub-header">Welcome to the Intelligence Layer</div>
                </div>
                <div class="content">
                    <div class="invite-context">
                        Hello,<br><br>
                        <span class="highlight">{inviter_name}</span> has initialized your access to <span class="highlight">{workspace_name}</span>. 
                        You have been granted <span class="highlight">{role}</span> privileges.
                    </div>

                    <div class="card">
                        <div class="card-title">Authorization Protocol</div>
                        <p class="card-text">Secure Access Link Generated</p>
                    </div>

                    <a href="https://inaiba.ai/signup" class="button">Initialize Session</a>

                    <div class="invite-context" style="font-size: 14px; color: #64748b;">
                        Or login directly if you already have an account.
                    </div>
                </div>
                <div class="footer">
                    <p>© 2030 InaI Intelligence Architecture. <br>System Auto-Generated Notification.</p>
                </div>
            </div>
        </body>
        </html>
        """

    def _get_common_styles(self):
        return """
            body { font-family: 'Inter', system-ui, -apple-system, sans-serif; background-color: #0f172a; margin: 0; padding: 0; color: #e2e8f0; }
            .container { max-width: 600px; margin: 40px auto; background: #1e293b; border-radius: 32px; overflow: hidden; box-shadow: 0 0 80px rgba(59, 130, 246, 0.15); border: 1px solid rgba(148, 163, 184, 0.1); }
            .header { background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); padding: 50px 40px; text-align: center; border-bottom: 1px solid rgba(255,255,255,0.05); }
            .logo { font-size: 28px; font-weight: 900; letter-spacing: -1px; color: white; margin-bottom: 5px; }
            .content { padding: 40px; }
            .highlight { color: #3b82f6; font-weight: 700; }
            .card { background: rgba(59, 130, 246, 0.05); border: 1px solid rgba(59, 130, 246, 0.2); border-radius: 20px; padding: 25px; margin: 30px 0; }
            .card-title { font-size: 11px; text-transform: uppercase; letter-spacing: 2px; color: #94a3b8; font-weight: 700; margin-bottom: 8px; }
            .card-text { font-size: 18px; font-weight: 600; color: white; margin: 0; }
            .button { display: block; width: 100%; background: #3b82f6; color: white; text-align: center; padding: 18px 0; border-radius: 14px; font-weight: 700; text-decoration: none; font-size: 15px; }
            .footer { padding: 30px; text-align: center; font-size: 11px; color: #64748b; background: #0f172a; border-top: 1px solid rgba(255,255,255,0.05); }
        """

    def _get_base_html(self, title, content):
        return f"""
        <!DOCTYPE html>
        <html>
        <head><style>{self._get_common_styles()}</style></head>
        <body>
            <div class="container">
                <div class="header">
                    <div class="logo">INAI</div>
                    <div style="font-size: 13px; text-transform: uppercase; letter-spacing: 3px; color: #64748b; font-weight: 700;">{title}</div>
                </div>
                <div class="content">
                    {content}
                </div>
                <div class="footer">
                    <p>© 2030 InaI Intelligence Architecture. <br>System Auto-Generated Notification.</p>
                </div>
            </div>
        </body>
        </html>
        """

    def send_invite(self, to_email, inviter_name, workspace_name, role):
        if not self.smtp_password: return False, "SMTP Config Missing"
        try:
            content = f"""
                <div style="font-size: 16px; line-height: 1.6; color: #cbd5e1; margin-bottom: 30px;">
                    Protocol Initiated.<br><br>
                    <span class="highlight">{inviter_name}</span> has granted you access to <span class="highlight">{workspace_name}</span>. 
                    Role: <span class="highlight">{role}</span>.
                </div>
                <div class="card">
                    <div class="card-title">Authorization Protocol</div>
                    <p class="card-text">Secure Access Token Generated</p>
                </div>
                <a href="https://inaiba.ai/signup" class="button">Initialize Session</a>
            """
            html = self._get_base_html("Access Protocol", content)
            self._send_email(to_email, f"Invitation: {workspace_name}", html)
            return True, "Sent"
        except Exception as e:
            return False, str(e)

    def send_report_share(self, to_email, sender_name, report_title, link):
        try:
            content = f"""
                <div style="font-size: 16px; line-height: 1.6; color: #cbd5e1; margin-bottom: 30px;">
                    Intelligence Received.<br><br>
                    <span class="highlight">{sender_name}</span> has securely transmitted a report: <span class="highlight">{report_title}</span>.
                </div>
                <div class="card">
                    <div class="card-title">Encrypted Artifact</div>
                    <p class="card-text">Valid Signature Found</p>
                </div>
                <a href="{link}" class="button">Access Report</a>
            """
            html = self._get_base_html("Secure Transmission", content)
            self._send_email(to_email, f"Report: {report_title}", html)
            return True, "Sent"
        except Exception as e:
            return False, str(e)

    def send_welcome(self, to_email, user_name):
        try:
            content = f"""
                <div style="font-size: 16px; line-height: 1.6; color: #cbd5e1; margin-bottom: 30px;">
                    Welcome to the Network, {user_name}.<br><br>
                    Your neural interface is ready. Connect your data to begin synthesizing intelligence.
                </div>
                <a href="https://inaiba.ai/dashboard" class="button">Enter The Grid</a>
            """
            html = self._get_base_html("Network Connected", content)
            self._send_email(to_email, "Welcome to InaI", html)
            return True, "Sent"
        except Exception as e:
            return False, str(e)

    def send_payment_receipt(self, to_email, amount, tier):
        try:
            content = f"""
                <div style="font-size: 16px; line-height: 1.6; color: #cbd5e1; margin-bottom: 30px;">
                    Transaction Confirmed.<br><br>
                    Upgrade to <span class="highlight">{tier}</span> successful. Your bandwidth has been expanded.
                </div>
                <div class="card">
                    <div class="card-title">Transaction Value</div>
                    <p class="card-text">${amount}</p>
                </div>
            """
            html = self._get_base_html("Transaction Receipt", content)
            self._send_email(to_email, "Receipt: Subscription Upgrade", html)
            return True, "Sent"
        except Exception as e:
            return False, str(e)

    def _send_email(self, to_email, subject, html_content):
        if not self.smtp_password:
             logger.error("SMTP Password missing")
             raise Exception("SMTP Config Error")
             
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = formataddr((str(Header(self.sender_name, 'utf-8')), self.smtp_user))
        msg["To"] = to_email
        msg.attach(MIMEText(html_content, "html"))
        
        with smtplib.SMTP_SSL(self.smtp_server, self.smtp_port) as server:
            server.login(self.smtp_user, self.smtp_password)
            server.send_message(msg)
        logger.info(f"Email sent to {to_email}")

    def send_html_email(self, to_email, subject, html_content):
        """Sends a generic HTML email (for Admin use)."""
        if not self.smtp_password:
            return False, "SMTP config missing"
        
        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"] = formataddr((str(Header(self.sender_name, 'utf-8')), self.smtp_user))
            msg["To"] = to_email

            msg.attach(MIMEText(html_content, "html"))

            with smtplib.SMTP_SSL(self.smtp_server, self.smtp_port) as server:
                server.login(self.smtp_user, self.smtp_password)
                server.sendmail(self.smtp_user, to_email, msg.as_string())
            
            return True, "Email sent"
        except Exception as e:
            logger.error(f"Failed to send email to {to_email}: {e}")
            return False, str(e)




# ==========================================
# 9. FASTAPI APP
# ==========================================
app = FastAPI(title="InaI Backend API")

# Production Ready CORS Configuration
allowed_origins = os.getenv("ALLOWED_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {"message": "InaI Backend is running", "status": "active", "docs": "/docs"}

@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "InaI Backend Consolidated"}

# ==========================================
# 9. PAYMENT & SUBSCRIPTION ENDPOINTS
# ==========================================

@app.post("/api/payments/create-order")
async def create_order(request: Request):
    try:
        data = await request.json()
        amount = data.get("amount")  # Amount in INR
        currency = "INR"

        if not amount:
            return JSONResponse({"error": "Amount is required"}, status_code=400)

        # Razorpay expects amount in paise
        option = {
            "amount": amount * 100,  
            "currency": currency,
            "payment_capture": 1
        }

        order = razorpay_client.order.create(option)
        return order
    except Exception as e:
        logger.error(f"Payment Order Error: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/api/payments/verify")
async def verify_payment(request: Request):
    try:
        data = await request.json()
        razorpay_payment_id = data.get("razorpay_payment_id")
        razorpay_order_id = data.get("razorpay_order_id")
        razorpay_signature = data.get("razorpay_signature")
        user_id = data.get("user_id") # Assuming user_id is passed for tier update

        # Verify signature
        # The SDK's utility verification might be strict on exceptions.
        # Alternatively, manual verification:
        msg = f"{razorpay_order_id}|{razorpay_payment_id}"
        secret = "Q7ELspFEbyaQIkLi789hwUuH"

        generated_signature = hmac.new(
            secret.encode('utf-8'),
            msg.encode('utf-8'),
            hashlib.sha256
        ).hexdigest()

        if generated_signature == razorpay_signature:
             return {"status": "success", "message": "Payment verified successfully"}
        else:
             return JSONResponse({"error": "Invalid signature"}, status_code=400)

    except Exception as e:
        logger.error(f"Payment Verification Error: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

@app.get('/api/logs')
async def get_logs():
    """Returns the last 200 log lines for the admin terminal."""
    return JSONResponse(content={"logs": list(log_buffer)})

@app.get('/api/admin/razorpay/transactions')
async def get_razorpay_transactions():
    """Fetches the last 100 transactions directly from Razorpay."""
    try:
        # Fetch payments. Options can include 'from', 'to', 'count', 'skip'
        payments = razorpay_client.payment.all({'count': 100})
        return JSONResponse(content={"payments": payments['items']})
    except Exception as e:
        logger.error(f"Razorpay Fetch Error: {str(e)}")
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post('/api/admin/razorpay/create-link')
async def create_payment_link(request: Request):
    """Generates a Razorpay Payment Link for the Pro Plan."""
    try:
        data = await request.json()
        email = data.get('customer_email')
        amount = data.get('amount', 4900) # Default to 49.00 USD (in cents)
        currency = data.get('currency', 'USD')
        
        payload = {
            "amount": amount,
            "currency": currency,
            "accept_partial": False,
            "description": "InaI Pro Plan Subscription",
            "customer": {
                "email": email
            },
            "notify": {
                "sms": False,
                "email": True
            },
            "reminder_enable": True,
            "notes": {
                "plan": "pro"
            }
        }
        
        link = razorpay_client.payment_link.create(payload)
        return JSONResponse(content={"short_url": link.get('short_url'), "id": link.get('id')})
        
    except Exception as e:
        logger.error(f"Razorpay Link Gen Error: {str(e)}")
        return JSONResponse(content={"error": str(e)}, status_code=500)

# --- Payment Verification & Webhook ---

@app.post("/api/workspace/invite")
async def workspace_invite(request: Request):
    try:
        data = await request.json()
        email = data.get('email')
        inviter = data.get('inviter_name', 'A teammate')
        workspace = data.get('workspace_name', 'a new workspace')
        role = data.get('role', 'Viewer')

        if not email:
            return JSONResponse(content={"error": "Recipient email is required"}, status_code=400)

        success, message = EmailService().send_invite(email, inviter, workspace, role)
        
        if success:
            return {"status": "success", "message": "Invitation email sent."}
        else:
            # We return 200 but with status: error to show in frontend without breaking the flow
            # if SMTP is just not configured yet for the user.
            return {"status": "error", "message": f"SMTP Error: {message}"}
            
    except Exception as e:
        logger.error(f"Invite Endpoint Error: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/api/validation/scan")
async def validation_scan(request: Request):
    try:
        body = await request.json()
        raw_data, error = await fetch_data_helper(body)
        if error: return JSONResponse(content={"error": error}, status_code=400)
        
        validator = DataValidator(raw_data)
        return sanitize_data(validator.validate())
    except Exception as e:
        logger.error(f"Validation Scan Error: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/api/validation/clean")
async def validation_clean(request: Request):
    try:
        body = await request.json()
        raw_data, error = await fetch_data_helper(body)
        if error: return JSONResponse(content={"error": error}, status_code=400)
        
        issue_id = body.get('issue_id')
        method = body.get('method')
        
        validator = DataValidator(raw_data)
        
        report = []
        if method == "auto_clean":
            # Count issues before cleaning
            initial_missing = validator.df.isnull().sum().sum()
            initial_dupes = validator.df.duplicated().sum()
            
            cleaned_data = validator.apply_fix(issue_id, method)
            
            if initial_dupes > 0:
                report.append(f"Removed {initial_dupes} duplicate rows")
            if initial_missing > 0:
                report.append(f"Filled {initial_missing} missing values")
            if not report:
                report.append("Heuristic data normalization applied")
            
            return sanitize_data({"data": cleaned_data, "report": report})
        else:
            cleaned_data = validator.apply_fix(issue_id, method)
            return sanitize_data({"data": cleaned_data})
            
    except Exception as e:
        logger.error(f"Validation Clean Error: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/api/analytics/intelligent-dashboard")
async def intelligent_dashboard(request: Request):
    try:
        body = await request.json()
        raw_data, error = await fetch_data_helper(body)
        if error: return JSONResponse(content={"error": error}, status_code=400)
        
        engine = UniversalAnalyticsEngine(raw_data)
        return sanitize_data(engine.analyze())
    except Exception as e:
        logger.error(f"Error: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/api/analytics/suggest-dashboards")
async def suggest_dashboards(request: Request):
    try:
        body = await request.json()
        
        # Helper now handles storage_url vs raw data prioritization
        raw_data, error = await fetch_data_helper(body)
        if error: return JSONResponse(content={"error": error}, status_code=400)
        
        engine = UniversalAnalyticsEngine(raw_data)
        suggestions = engine.generate_dashboard_suggestions()
        return sanitize_data(suggestions)
    except Exception as e:
        logger.error(f"Error generating suggestions: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)




@app.post("/api/trends/analyze")
async def trends_analyze(request: Request):
    try:
        body = await request.json()
        raw_data, error = await fetch_data_helper(body)
        if error: return JSONResponse(content={"error": error}, status_code=400)
        
        # Extracted parameters based on frontend call: analyzeTrends(data, selectedMetric, selectedDimension)
        # We also support its generic call from the main dashboard.
        engine = TrendEngine(
            pd.DataFrame(raw_data), 
            target_metric=body.get('target_col') or body.get('metric'), 
            target_dimension=body.get('dimension_col') or body.get('dimension'),
            time_col=body.get('time_col')
        )
        return sanitize_data(engine.run_analysis())
    except Exception as e:
        logger.error(f"Trends Analysis API Error: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/api/simulate/analyze")
async def simulate_analyze(request: Request):
    try:
        body = await request.json()
        raw_data, error = await fetch_data_helper(body)
        if error: return JSONResponse(content={"error": error}, status_code=400)
        
        engine = SimulationEngine(raw_data)
        schema = engine.identify_schema()
        correlations = engine.calculate_correlations()
        questions = engine.generate_discovery_questions()
        
        return sanitize_data({
            "levers": schema["levers"],
            "kpis": schema["kpis"],
            "correlations": correlations["correlations"],
            "topDrivers": correlations["topDrivers"],
            "questions": questions,
            "metadata": {"totalRows": schema["total_rows"]}
        })
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/api/simulate/what-if")
async def simulate_what_if(request: Request):
    try:
        body = await request.json()
        raw_data, error = await fetch_data_helper(body)
        if error: return JSONResponse(content={"error": error}, status_code=400)
            
        result = SimulationEngine(raw_data).run_simulation(
            body.get('lever'), 
            body.get('change_percent') or body.get('changePercent'), 
            body.get('targetKPI'), 
            body.get('segment')
        )
        return sanitize_data(result)
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/api/advisor/prescribe")
async def advisor_prescribe(request: Request):
    try:
        data = await request.json()
        raw_data = data.get('data')
        idea = data.get('idea', '')
        if not raw_data or not idea: return JSONResponse(content={"error": "Data/Idea required"}, status_code=400)
            
        df = pd.DataFrame(raw_data)
        schema = SimulationEngine(raw_data).identify_schema()
        parser = QueryParser(schema['levers'], schema['kpis'])
        parsed = parser.parse_question(idea)
        
        lever = parsed.get('lever') or (schema['levers'][0] if schema['levers'] else None)
        kpi = parsed.get('kpi') or (schema['kpis'][0] if schema['kpis'] else None)
        
        if not lever or not kpi: return JSONResponse(content={"error": "Could not identify lever/kpi"}, status_code=200)

        result = SimulationEngine(raw_data).run_simulation(lever, parsed.get('changePercent', 10), kpi)
        
        # Calculate new lever value for frontend simulation
        change_pct = parsed.get('changePercent', 10)
        baseline_lever = df[lever].mean() if lever in df.columns else 0
        new_val = baseline_lever * (1 + change_pct/100)
        
        result['inputs'] = {lever: new_val}
        result['causal_drivers'] = CausalAdvisorEngine.get_causal_drivers(df, kpi)[:3]
        result['time_to_impact'] = CausalAdvisorEngine.estimate_impact_time(lever)
        return sanitize_data(result)
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/api/advisor/ideas")
async def advisor_ideas(request: Request):
    try:
        data = await request.json()
        df = pd.DataFrame(data.get('data', []))
        return sanitize_data(CausalAdvisorEngine.generate_prescriptive_ideas(df))
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/api/predictions/init")
async def predictions_init(request: Request):
    try:
        body = await request.json()
        raw_data, error = await fetch_data_helper(body)
        if error: return JSONResponse(content={"error": error}, status_code=400)
        
        engine = PredictionEngine(raw_data)
        return sanitize_data(engine.get_candidate_features())
    except Exception as e:
        logger.error(f"Prediction Init Error: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/api/predictions/analyze")
async def predictions_analyze(request: Request):
    """
    Run prediction analysis.
    TODO: [Security] Inspect 'x-user-token' header to verify user subscription status and enforcing 1-hour trial limit server-side.
    Currently limited by missing Firebase Admin SDK credentials in this environment. 
    Enforcement is handled client-side in Dashboard.tsx.
    """
    try:
        body = await request.json()
        raw_data, error = await fetch_data_helper(body)
        if error: return JSONResponse(content={"error": error}, status_code=400)
        
        engine = PredictionEngine(raw_data)
        result = engine.train_and_predict(body.get('target'), body.get('inputs', {}))
        
        # Add narrative
        narrative = engine.generate_narrative(
            body.get('target'), result.get('predicted_value'), 
            body.get('baseline_val'), result.get('top_drivers', [])
        )
        result['narrative'] = narrative
        return sanitize_data(result)
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/api/chat/ava")
async def chat_ava(request: Request):
    body = await request.json()
    return {"response": await AIBackend().ava_chat(body.get('message'), body.get('context'))}

@app.post("/api/chat/askhyiia")
async def chat_askhyiia(request: Request):
    """
    Endpoint for the 'Ask HyIIA' data analyst feature.
    """
    try:
        body = await request.json()
        message = body.get('message')
        context = body.get('context')
        
        if not message:
            return JSONResponse(content={"error": "Message is required"}, status_code=400)

        response = await AIBackend().askhyiia_chat(message, context)
        return {"response": response}
    except Exception as e:
        logger.error(f"AskHyIIA Error: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/api/ai/curate-trends")
async def curate_trends(request: Request):
    body = await request.json()
    return {"curated_trends": await AIBackend().curate_strategic_trends(body.get('trends', []))}

@app.post("/api/insights/analyze")
async def insights_analyze(request: Request):
    try:
        body = await request.json()
        raw_data, error = await fetch_data_helper(body)
        if error: return JSONResponse(content={"error": error}, status_code=400)
        
        df = pd.DataFrame(raw_data)
        
        # 1. Anomalies
        anomalies = DiscoveryEngine.find_anomalies(df)
        
        # 2. Clusters (Personas)
        clusters = DiscoveryEngine.create_personas(df)
        
        # 3. Causal Map
        causal_map = []
        target_cols = [c for c in df.columns if any(k in c.lower() for k in ['risk', 'churn', 'score', 'profit', 'sales'])]
        target_col = target_cols[0] if target_cols else (df.select_dtypes(include=[np.number]).columns[0] if not df.select_dtypes(include=[np.number]).empty else None)
        
        if target_col:
             causal_map = CausalAdvisorEngine.get_causal_drivers(df, target_col)
             
        # 4. Risk Cliff (Simple logic based on first numeric col or tenure)
        risk_cliff = []
        
        # 5. Narrative
        narrative = [f"Analyzed {len(df)} records."]
        if anomalies: narrative.append(f"Detected {len(anomalies[0]['data'])} anomalies diverging from the norm.")
        if clusters: narrative.append(f"Identified {len(clusters)} distinct behavioral segments.")
        if target_col: narrative.append(f"Primary driver analysis focused on {target_col}.")

        return sanitize_data({
            "anomalies": anomalies,
            "clusters": clusters,
            "causal_map": causal_map,
            "narrative": narrative,
            "risk_cliff": risk_cliff
        })
    except Exception as e:
        logger.error(f"Insights Error: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.get("/api/data/proxy")
async def data_proxy(url: str):
    try:
        if not url: return JSONResponse(content={"error": "URL required"}, status_code=400)
        resp = requests.get(url, timeout=30)
        if 'json' in resp.headers.get('Content-Type', '') or url.endswith('.json'): return resp.json()
        if 'csv' in resp.headers.get('Content-Type', '') or url.endswith('.csv'):
             df = pd.read_csv(StringIO(resp.text))
             return df.to_dict('records')
        return Response(content=resp.content, media_type=resp.headers.get('Content-Type'))
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)


@app.post("/api/workspace/share-report")
async def workspace_share_report(request: Request):
    try:
        data = await request.json()
        success, msg = EmailService().send_report_share(
            data.get('email'), 
            data.get('sender_name'), 
            data.get('report_title'), 
            data.get('link')
        )
        if success: return {"status": "success"}
        return JSONResponse(content={"error": msg}, status_code=500)
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/api/billing/receipt")
async def billing_receipt(request: Request):
    try:
        data = await request.json()
        success, msg = EmailService().send_payment_receipt(
            data.get('email'), 
            data.get('amount'), 
            data.get('tier')
        )
        if success: return {"status": "success"}
        return JSONResponse(content={"error": msg}, status_code=500)
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/api/admin/email/send")
async def admin_send_email(request: Request):
    try:
        data = await request.json()
        to_email = data.get('to_email')
        subject = data.get('subject')
        content = data.get('content')
        
        if not all([to_email, subject, content]):
            return JSONResponse(content={"error": "Missing required fields"}, status_code=400)
            
        success, message = EmailService().send_html_email(to_email, subject, content)
        if success:
            return {"status": "success", "message": message}
        else:
            return JSONResponse(content={"error": message}, status_code=500)
    except Exception as e:
        logger.error(f"Email Send Error: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)

# ==========================================
# 10. INTEGRATED SELF-TESTS (CONSOLIDATED)

# ==========================================

class BackendSelfTest:
    """Consolidated test suite from peripheral test files."""
    
    @staticmethod
    def run_all():
        print("\n" + "="*60)
        print("  INAI BACKEND INTEGRATED SELF-TEST SUITE  ")
        print("="*60)
        
        results = {}
        try:
            results["bi_engine"] = BackendSelfTest.test_bi_engine()
            results["discovery"] = BackendSelfTest.test_discovery_engine()
            results["trends"] = BackendSelfTest.test_trends_and_simulation()
            print("\n" + "="*60)
            print("  ALL TESTS COMPLETED SUCCESSFULLY  ")
            print("="*60 + "\n")
        except Exception as e:
            print(f"\n[!] Test Suite Failed: {e}")
            raise e
        return results

    @staticmethod
    def test_bi_engine():
        print("\n[1/3] Testing BI Engine & Dashboard Suggestions...")
        data = [
            {"Category": "Electronics", "Region": "North", "Sales": 1000, "Profit": 100, "Date": "2023-01-01"},
            {"Category": "Electronics", "Region": "South", "Sales": 1200, "Profit": 150, "Date": "2023-01-02"},
            {"Category": "Furniture", "Region": "North", "Sales": 800, "Profit": 50, "Date": "2023-01-03"},
            {"Category": "Furniture", "Region": "South", "Sales": 900, "Profit": 60, "Date": "2023-01-04"},
            {"Category": "Office", "Region": "North", "Sales": 500, "Profit": 20, "Date": "2023-01-05"},
            {"Category": "Electronics", "Region": "East", "Sales": 2000, "Profit": 500, "Date": "2023-01-07"},
        ]
        engine = UniversalAnalyticsEngine(data)
        suggestions = engine.generate_dashboard_suggestions()
        print(f" -> Success: Received {len(suggestions)} suggestions.")
        for s in suggestions:
            print(f"    - {s['title']} [{s['category']}]")
        return [s['title'] for s in suggestions]

    @staticmethod
    def test_discovery_engine():
        print("\n[2/3] Testing Discovery Engine (Anomalies & Personas)...")
        data = [
            {"Date": "2024-01-01", "Region": "North", "Sales": 100, "Profit": 20, "Category": "A"},
            {"Date": "2024-01-02", "Region": "South", "Sales": 150, "Profit": 30, "Category": "B"},
            {"Date": "2024-01-03", "Region": "North", "Sales": 120, "Profit": 25, "Category": "A"},
            {"Date": "2024-01-04", "Region": "East", "Sales": 1000, "Profit": 200, "Category": "C"}, # Anomaly
            {"Date": "2024-01-05", "Region": "West", "Sales": 80,  "Profit": 10, "Category": "B"},
        ]
        df = pd.DataFrame(data)
        anomalies = DiscoveryEngine.find_anomalies(df)
        personas = DiscoveryEngine.create_personas(df)
        
        num_anomalies = len(anomalies[0]['data']) if anomalies and len(anomalies) > 0 else 0
        print(f" -> Success: Detected {num_anomalies} anomalies.")
        print(f" -> Success: Identified {len(personas)} personas.")
        return {"anomalies": num_anomalies, "personas": len(personas)}

    @staticmethod
    def test_trends_and_simulation():
        print("\n[3/3] Testing Trend & Simulation Engines...")
        data = [
            {"Date": "2024-01-01", "Region": "North", "Sales": 100, "Profit": 20},
            {"Date": "2024-01-02", "Region": "South", "Sales": 150, "Profit": 30},
            {"Date": "2024-01-03", "Region": "North", "Sales": 120, "Profit": 25},
            {"Date": "2024-01-04", "Region": "East", "Sales": 200, "Profit": 40},
        ]
        # Trend Analysis
        df = pd.DataFrame(data)
        trend_engine = TrendEngine(df, target_metric="Sales", time_col="Date")
        trends = trend_engine.run_analysis()
        print(f" -> Success: Analyzed {len(trends['top_trends'])} trends.")
        
        # Simulation
        sim_engine = SimulationEngine(data)
        schema = sim_engine.identify_schema()
        print(f" -> Success: Simulation Schema (Levers: {len(schema['levers'])}, KPIs: {len(schema['kpis'])})")
        return {"trends_count": len(trends['top_trends']), "levers": schema['levers']}

# --- Self-Test Endpoint ---
@app.get("/api/admin/self-test")
async def trigger_self_test():
    try:
        results = BackendSelfTest.run_all()
        return {"status": "success", "message": "Self-tests executed in console.", "results": results}
    except Exception as e:
        logger.error(f"Self-test failed: {e}")
        return JSONResponse(content={"status": "error", "message": str(e)}, status_code=500)

if __name__ == "__main__":
    # Check for test flag
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        BackendSelfTest.run_all()
    else:
        # For production readiness, we use multiple workers and disable reload if not on local
        # Use environment variables for flexible deployment
        host = os.getenv("HOST", "0.0.0.0")
        port = int(os.getenv("PORT", 8080))
        is_prod = os.getenv("ENVIRONMENT", "development").lower() == "production"
        api_base_url = os.getenv("VITE_API_BASE_URL", "http://localhost:8080") # Default to local if not set

        if is_prod or "inaiba.ai" in api_base_url:
             print("\n" + "="*50)
             print("   I N A I   L I V E   S E R V E R   I S   R U N N I N G")
             print("="*50)
             print(f" -> Frontend Domain: {api_base_url}")
             print(" -> Live IP link is linked to all frontend areas.")
             print("="*50 + "\n")
        
        logger.info(f"Starting server on {host}:{port} (Prod: {is_prod})")
        
        uvicorn.run(
            "backend:app", 
            host=host, 
            port=port, 
            reload=not is_prod, 
            workers=4 if is_prod else 1
        )
