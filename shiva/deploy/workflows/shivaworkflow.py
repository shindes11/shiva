import asyncio
from llama_index.core.workflow import (
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)
from llama_index.llms.azure_openai import AzureOpenAI
from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding
from sqlalchemy import create_engine, text 
from sqlalchemy.engine import Result
import json
import re
import pandas as pd
import numpy as np
from prompt import WORKFLOW_PROMPT_TEMPLATE2
# load env variables
from dotenv import load_dotenv
load_dotenv()
import os 
import sys
database_connection=os.getenv("PROD_DATABASE_URL")
# Ensure local package imports (e.g., agents, memory) resolve when run as a script
sys.path.append(os.path.dirname(__file__))
# AzureOpenAI initialization
llm = AzureOpenAI(
    model='gpt-4o',
    temperature=0.0,
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    azure_deployment=os.getenv("AZURE_DEPLOYMENT_NAME")
)

try:
    from .agents.sql_agent import SQLQueryFlow
    from .agents.graph_generator import GraphGeneratorFlow
    from .agents.recommendation_agent import RecommendationFlow
    from .agents.correlation_agent import CorrelationFlow
    from .agents.seasonality_agent import SeasonalityFlow
    from .agents.rag_agent import RagFlow
    from .agents.graph_explainer import GraphFlow
    from .agents.gcode_generator import GcodeGeneratorFlow
    from .agents.color_classification import ColorClassificationFlow
    from .agents.downtime_pareto import ParetoFlow
    from .agents.detect_anomaly import AnomalyDetectionFlow
    from .agents.info_agent import InfoFlow
    from .agents.cycletime_recommendation import cycletimeRecommendationFlow
    from .agents.tenant_info import TenantInfoQueryFlow
    from .agents.production_agent import ProductionReportFlow
except ImportError:
    from agents.sql_agent import SQLQueryFlow
    from agents.graph_generator import GraphGeneratorFlow
    from agents.recommendation_agent import RecommendationFlow
    from agents.correlation_agent import CorrelationFlow
    from agents.seasonality_agent import SeasonalityFlow
    from agents.rag_agent import RagFlow
    from agents.graph_explainer import GraphFlow
    from agents.gcode_generator import GcodeGeneratorFlow
    from agents.color_classification import ColorClassificationFlow
    from agents.downtime_pareto import ParetoFlow
    from agents.detect_anomaly import AnomalyDetectionFlow
    from agents.info_agent import InfoFlow
    from agents.tenant_info import TenantInfoQueryFlow
    from agents.cycletime_recommendation import cycletimeRecommendationFlow
    from agents.production_agent import ProductionReportFlow    
#from .agents.stat_summary_agent import StatsSummaryFlow
#from .agents.tenant_info import TenentInfoQueryFlow
try:
    from .agents.gcode_explainer import  GcodeFlow
    from .agents.cnc_machine import CNCMachineFlow
    from .agents.spc_rules_agent import SPCRulesFlow
    from .agents.tool_expert_agent import ToolExpertFlow
except ImportError:
    from agents.gcode_explainer import  GcodeFlow
    from agents.cnc_machine import CNCMachineFlow
    from agents.spc_rules_agent import SPCRulesFlow
    from agents.tool_expert_agent import ToolExpertFlow
try:
    from .tools.functions import decodeJwt
except ImportError:
    from tools.functions import decodeJwt
try:
    from .memory import add_context, get_last_answer, get_recent_context, get_last_pair_snippet
except ImportError:
    from memory import add_context, get_last_answer, get_recent_context, get_last_pair_snippet
from collections import OrderedDict
from typing import Optional, Tuple

def _extract_token_substring(user_query: str) -> Tuple[str, str]:
    """
    Returns (query_without_token, token_substring_preserved_or_empty)
    token format expected like token:'...'
    """
    token_keyword = "token:"
    if token_keyword in user_query:
        token_start = user_query.find(token_keyword)
        # include token: and following quoted token
        quote_start = user_query.find("'", token_start)
        if quote_start != -1:
            quote_end = user_query.find("'", quote_start + 1)
            if quote_end != -1:
                token_sub = user_query[token_start:quote_end + 1]  # e.g., token:'...'
                # remove token segment from query for manipulation
                base = (user_query[:token_start] + user_query[quote_end + 1:]).strip()
                return base.strip(), token_sub
    return user_query, ""

def build_effective_query_fast(user_query: str, user_id: str | None) -> str:
    """
    Fast, no-LLM augmentation:
    - If the query looks referential, prepend a compact prior Q/A snippet.
    - Preserve token substring verbatim if present.
    """
    base, token_sub = _extract_token_substring(user_query)
    lowered = base.strip().lower()
    # Greetings or generic chit-chat should NOT use previous context
    greetings = {
        "hi", "hello", "hey", "hiya", "yo", "sup", "good morning",
        "good afternoon", "good evening", "howdy", "namaste", "hola", "hii"
    }
    thanks_terms = {"thanks", "thank you", "thx", "ty", "tnx"}
    if lowered in greetings or lowered in thanks_terms:
        return user_query
    # Triggers for contextual augmentation (referential cues)
    referential_triggers = (
        " it ", " this ", " that ", " those ", " these ",
        " above ", " previous ", " earlier ",
        " explain", " details", " more details", " clarify",
        " why ", " how ", " continue", " go on", " what does", " summarize"
    )
    # Add word-boundary guards for one-word forms at edges
    edge_triggers = ("it", "this", "that")
    has_edge = lowered in edge_triggers
    should_augment = has_edge or any(trig in f" {lowered} " for trig in referential_triggers)
    if not should_augment:
        return user_query
    pair = get_last_pair_snippet(user_id, max_chars=800)
    if not pair:
        return user_query
    prev_q = pair["question"]
    prev_a_snip = pair["answer_snippet"]
    # Compose a self-contained query without calling LLM
    composed = (
        f"Follow-up to previous exchange.\n"
        f"Previous question: {prev_q}\n"
        f"Previous answer (snippet): {prev_a_snip}\n"
        f"User's current query: {base.strip()}"
    ).strip()
    if token_sub:
        composed = f"{composed} {token_sub}"
    return composed
class MainFlowIdentification(Event):
    user_query: str
    workflow_name: Optional[str]
    message: Optional[str] = None

class FlowIdentificationResult(Workflow):
    def __init__(self, llm, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.llm = llm
        self._classify_cache: OrderedDict[str, str] = OrderedDict()
        self._classify_cache_max = 128
        self.workflows = {
            "SQLQueryFlow": SQLQueryFlow(llm=llm, timeout=60000, verbose=True),
            "analyze_seasonality": SeasonalityFlow(llm=llm, timeout=60000, verbose=True),
            "SPCRulesFlow": SPCRulesFlow(llm=llm, timeout=60000, verbose=True),
            "correlation": CorrelationFlow(llm=llm, timeout=60000, verbose=True),
            "pareto": ParetoFlow(llm=llm, timeout=60000, verbose=True),
            "RAGFlow": RagFlow(llm=llm, timeout=60000, verbose=True),
            "GreetingsFlow": InfoFlow(llm=llm, timeout=60000, verbose=True),
            "RecommendationFlow": RecommendationFlow(llm=llm, timeout=60000, verbose=True),
            "color_classification": ColorClassificationFlow(llm=llm, timeout=60000, verbose=True),
            "AnomalyDetectionFlow": AnomalyDetectionFlow(llm=llm, timeout=60000, verbose=True),
            "GraphFlow": GraphFlow(llm=llm, timeout=60000, verbose=True),
            "GraphGeneratorFlow" : GraphGeneratorFlow(llm,timeout = 60000,verbose=True),
            "GcodeGeneratorFlow" : GcodeGeneratorFlow(llm,timeout = 60000,verbose=True),
            "cycletimeRecommendationFlow" : cycletimeRecommendationFlow(llm,timeout = 60000,verbose=True),
           # "StatsSummaryFlow" : StatsSummaryFlow(llm,timeout = 60000,verbose=True),
             "TenantInfoQueryFlow": TenantInfoQueryFlow(llm, timeout=60000, verbose=True),
            "GcodeFlow": GcodeFlow(llm, timeout=60000, verbose=True),
            "CNCMachineFlow": CNCMachineFlow(llm, timeout=60000, verbose=True),
            "ToolExpertFlow": ToolExpertFlow(llm=llm, timeout=60000, verbose=True),
            "ProductionReportFlow":ProductionReportFlow(llm=llm, timeout=60000, verbose=True)
        }

    @step
    async def classify_workflow(self, ev: StartEvent) -> MainFlowIdentification:
        user_query = ev.query
        # Augment the incoming query with recent context BEFORE classification (no LLM)
        # Extract user_id from token if present
        user_id = None
        try:
            token_keyword = "token:"
            if token_keyword in user_query:
                token_start = user_query.find(token_keyword) + len(token_keyword)
                token_start = user_query.find("'", token_start) + 1
                token_end = user_query.find("'", token_start)
                token = user_query[token_start:token_end]
                decoded_token = decodeJwt(token)
                if decoded_token:
                    user_id = decoded_token.get("user_id")
        except Exception:
            user_id = None
        effective_query = build_effective_query_fast(user_query, user_id)

        # Simple LRU cache for classification
        workflow_name = self._classify_cache.get(effective_query)
        if workflow_name is None:
            prompt = WORKFLOW_PROMPT_TEMPLATE2.format(user_query=effective_query)
            workflow_name = (await self.llm.acomplete(prompt)).text.strip()
            self._classify_cache[effective_query] = workflow_name
            if len(self._classify_cache) > self._classify_cache_max:
                # pop oldest
                self._classify_cache.popitem(last=False)
        else:
            # move to end (most recent)
            self._classify_cache.move_to_end(effective_query)
        print(workflow_name)
        if workflow_name in self.workflows:
            return MainFlowIdentification(workflow_name=workflow_name, user_query=effective_query)
        else:
            return MainFlowIdentification(workflow_name=None, user_query=effective_query, message="I'm not sure I understand your question. Could you provide more details?")

    @step
    async def execute_workflow(self, ev: MainFlowIdentification) -> StopEvent:
        workflow_name = ev.workflow_name
        user_query = ev.user_query
        message = ev.message
        # Try to extract user_id from JWT token in the query (if present)
        user_id = None
        try:
            token_keyword = "token:"
            if token_keyword in user_query:
                token_start = user_query.find(token_keyword) + len(token_keyword)
                token_start = user_query.find("'", token_start) + 1
                token_end = user_query.find("'", token_start)
                token = user_query[token_start:token_end]
                decoded_token = decodeJwt(token)
                if decoded_token:
                    user_id = decoded_token.get("user_id")
        except Exception:
            user_id = None
        # Fast, no-LLM rewrite using recent context (preserve token as-is)
        effective_query = build_effective_query_fast(user_query, user_id)
        # Handle referential queries like "explain it" by using the previous result
        lowered = user_query.strip().lower()
        referential_phrases = {
            "explain it", "explain this", "explain that",
            "summarize it", "summarize this", "summarize that",
            "what does it mean", "what does this mean", "what does that mean",
            "explain", "details", "more details", "clarify it", "clarify this"
        }
        if lowered in referential_phrases or any(lowered.startswith(p) for p in ["explain ", "summarize ", "clarify "]):
            last_answer = get_last_answer(user_id)
            if not last_answer:
                return StopEvent(result="I couldn't find previous context to explain. Please provide more details.")
            explain_prompt = f"""
                    You are an assistant. The user asked to explain the previous result.
                    Previous result:
                    {last_answer}

                    Task:
                    - Explain the above result clearly and concisely in simple terms.
                    - Avoid code fences or extraneous formatting.
                    """
            try:
                explanation = (await self.llm.acomplete(explain_prompt)).text.strip()
            except Exception:
                explanation = "Sorry, I couldn't generate an explanation right now. Please try again."
            # Record this Q/A in memory
            add_context(user_id, user_query, explanation)
            return StopEvent(result=explanation)

        if workflow_name is None:
            # Record the message as a response for continuity
            add_context(user_id, user_query, str(message))
            return StopEvent(result=message)

        selected_workflow = self.workflows.get(workflow_name)

        if selected_workflow:
            try:
                result_event = await selected_workflow.run(query=effective_query)
                print(result_event)
            except Exception:
                safe_message = "Sorry, something went wrong while processing your request. Please try again."
                try:
                    add_context(user_id, user_query, safe_message)
                except Exception:
                    pass
                return StopEvent(result=safe_message)
            else:
                # Persist Q/A in memory for follow-up queries
                try:
                    add_context(user_id, user_query, str(result_event))
                except Exception:
                    pass
                return StopEvent(result=result_event)
        else:
            return StopEvent(result="Sorry, something went wrong. Please try again.")
def build_workflow() -> FlowIdentificationResult:
    return FlowIdentificationResult(llm=llm, timeout=600000.0)

# while True:
#     async def main():
#         w = FlowIdentificationResult(llm, timeout=6000, verbose=False)
        
#         result = await w.run(query=input("Enter Your Questions :"))
        
#         print(str(result))

# # To run the main function, use asyncio.run()
#     asyncio.run(main())








