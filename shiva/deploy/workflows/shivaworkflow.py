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
import logging
from prompt import WORKFLOW_PROMPT_TEMPLATE2

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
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
from typing import Optional, Tuple, List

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

# Validation prompt template
VALIDATION_PROMPT_TEMPLATE = """
You are a response validator. Your task is to evaluate whether an AI assistant's response adequately answers a user's query.

User Query: "{user_query}"

Agent Response: "{agent_response}"

Evaluate the response based on these criteria:
1. Does the response directly answer the user's question?
2. Is the response relevant and complete?
3. Does it contain meaningful information (not just generic error messages)?
4. Does it match the intent of the query?

Common failure patterns to watch for:
- Generic error messages like "Sorry, something went wrong", "I don't understand", "Could you provide more details?"
- Empty or very short responses that don't address the query
- Responses that indicate no data found when the query should return data
- Technical error messages exposed to users (SQL errors, code exceptions, etc.)
- Responses that are completely off-topic

Respond with ONLY one word: "VALID" if the response is satisfactory, or "INVALID" if it fails any of the criteria above.
"""

# Follow-up validation prompt template
FOLLOWUP_VALIDATION_PROMPT_TEMPLATE = """
You are a response validator for follow-up questions. A user asked a follow-up question that references a previous question.

Previous Question: "{previous_question}"
Previous Answer: "{previous_answer}"

Current Follow-up Question: "{current_question}"
Selected Workflow: "{workflow_name}"
Agent Response: "{agent_response}"

Evaluate based on these criteria:
1. Is the current question a valid follow-up to the previous question? (Does it reference or build upon the previous context?)
2. Is the selected workflow appropriate for answering this follow-up question in context?
3. Does the response correctly address the follow-up question while maintaining context from the previous question?
4. Does the response make sense given the previous conversation?

Respond with ONLY one word: "VALID" if the follow-up is handled correctly, or "INVALID" if:
- The workflow is inappropriate for the follow-up
- The response doesn't address the follow-up correctly
- The response ignores the previous context when it should use it
- The response is off-topic or doesn't make sense as a follow-up
"""

def is_followup_question(user_query: str, user_id: Optional[str] = None) -> Tuple[bool, Optional[dict]]:
    """
    Determines if a question is a follow-up to a previous question.
    Returns (is_followup, previous_context_dict) where previous_context_dict contains:
    - question: previous question
    - answer: previous answer
    """
    if not user_id:
        return False, None
    
    base, _ = _extract_token_substring(user_query)
    lowered = base.strip().lower()
    
    # Check for explicit follow-up indicators
    followup_indicators = [
        " it ", " this ", " that ", " those ", " these ",
        " above ", " previous ", " earlier ", " last ",
        " only ", " for ", " give me ", " show me ",
        " what about ", " how about ", " what is ", " what was "
    ]
    
    # Check for single-word references
    single_word_refs = ["it", "this", "that", "only", "for"]
    
    is_followup = False
    if lowered in single_word_refs:
        is_followup = True
    elif any(indicator in f" {lowered} " for indicator in followup_indicators):
        is_followup = True
    elif any(lowered.startswith(ind.strip()) for ind in followup_indicators):
        is_followup = True
    
    if is_followup:
        # Get previous context
        pair = get_last_pair_snippet(user_id, max_chars=1000)
        if pair:
            return True, {
                "question": pair.get("question", ""),
                "answer": pair.get("answer_snippet", "")
            }
    
    return False, None

def rule_based_validation(response: str) -> bool:
    """
    Rule-based validation checks for common failure patterns.
    Returns True if response passes, False if it fails.
    """
    logger.info(f"[VALIDATION] Starting rule-based validation. Response length: {len(response) if response else 0}")
    
    if not response or len(response.strip()) == 0:
        logger.warning("[VALIDATION] Rule-based check FAILED: Empty or null response")
        return False
    
    response_lower = response.lower().strip()
    
    # Generic error messages
    generic_errors = [
        "sorry, something went wrong",
        "i don't understand",
        "could you provide more details",
        "i'm not sure i understand",
        "please try again",
        "something went wrong",
        "error occurred",
        "failed to",
        "unable to",
        "could not",
        "i couldn't find",
        "no data available",
        "no information",
    ]
    
    # Check if response is just a generic error
    for error in generic_errors:
        if error in response_lower:
            # But allow if it's part of a longer, meaningful response
            if len(response_lower) < 100:
                logger.warning(f"[VALIDATION] Rule-based check FAILED: Generic error message detected: '{error}'")
                return False
    
    # Check for SQL errors or technical exceptions
    technical_errors = [
        "sql error",
        "syntax error",
        "exception",
        "traceback",
        "typeerror",
        "valueerror",
        "attributeerror",
        "keyerror",
        "indexerror",
    ]
    
    for error in technical_errors:
        if error in response_lower:
            logger.warning(f"[VALIDATION] Rule-based check FAILED: Technical error detected: '{error}'")
            return False
    
    # Check if response is too short to be meaningful (unless it's a simple greeting)
    if len(response.strip()) < 10 and "hello" not in response_lower and "hi" not in response_lower:
        logger.warning("[VALIDATION] Rule-based check FAILED: Response too short")
        return False
    
    logger.info("[VALIDATION] Rule-based check PASSED")
    return True

async def validate_followup_response_async(
    llm, 
    current_question: str, 
    previous_question: str, 
    previous_answer: str,
    workflow_name: str,
    agent_response: str
) -> bool:
    """
    Validates follow-up questions to ensure they're handled correctly with context.
    Returns True if valid, False otherwise.
    """
    logger.info(f"[FOLLOWUP_VALIDATION] Validating follow-up question...")
    logger.info(f"[FOLLOWUP_VALIDATION] Previous Q: {previous_question[:100]}...")
    logger.info(f"[FOLLOWUP_VALIDATION] Current Q: {current_question[:100]}...")
    logger.info(f"[FOLLOWUP_VALIDATION] Workflow: {workflow_name}")
    
    try:
        prompt = FOLLOWUP_VALIDATION_PROMPT_TEMPLATE.format(
            previous_question=previous_question,
            previous_answer=previous_answer[:500],  # Limit length
            current_question=current_question,
            workflow_name=workflow_name or "None",
            agent_response=agent_response
        )
        validation_result = (await llm.acomplete(prompt)).text.strip().upper()
        logger.info(f"[FOLLOWUP_VALIDATION] LLM result: {validation_result}")
        
        if "VALID" in validation_result:
            logger.info("[FOLLOWUP_VALIDATION] ✓ Follow-up validation PASSED")
            return True
        else:
            logger.warning("[FOLLOWUP_VALIDATION] ✗ Follow-up validation FAILED")
            return False
    except Exception as e:
        logger.error(f"[FOLLOWUP_VALIDATION] Error in follow-up validation: {e}")
        # Fall back to regular validation
        return await validate_response_async(llm, current_question, agent_response)

async def validate_response_async(llm, user_query: str, agent_response: str, previous_context: Optional[dict] = None) -> bool:
    """
    Comprehensive validation using both LLM and rule-based checks.
    If previous_context is provided, also validates as a follow-up question.
    Returns True if response is valid, False otherwise.
    """
    logger.info(f"[VALIDATION] Starting validation for query: '{user_query[:100]}...'")
    logger.info(f"[VALIDATION] Response preview: '{agent_response[:200]}...'")
    
    # First, do rule-based validation
    rule_based_result = rule_based_validation(agent_response)
    if not rule_based_result:
        logger.warning("[VALIDATION] Overall validation FAILED: Rule-based check failed")
        return False
    
    # If this is a follow-up question, do specialized follow-up validation
    if previous_context:
        logger.info("[VALIDATION] Detected follow-up question - running follow-up validation...")
        # Note: workflow_name will be passed separately in validate_response step
        # For now, do regular validation but we'll enhance this in the step
        pass
    
    # Then, do LLM-based validation
    try:
        logger.info("[VALIDATION] Running LLM-based validation...")
        prompt = VALIDATION_PROMPT_TEMPLATE.format(
            user_query=user_query,
            agent_response=agent_response
        )
        validation_result = (await llm.acomplete(prompt)).text.strip().upper()
        logger.info(f"[VALIDATION] LLM validation result: {validation_result}")
        
        # Check if LLM says valid
        if "VALID" in validation_result:
            logger.info("[VALIDATION] Overall validation PASSED: Both rule-based and LLM checks passed")
            return True
        else:
            logger.warning("[VALIDATION] Overall validation FAILED: LLM check failed")
            return False
    except Exception as e:
        logger.error(f"[VALIDATION] Error in LLM validation: {e}")
        # If LLM validation fails, fall back to rule-based result
        fallback_result = rule_based_validation(agent_response)
        logger.info(f"[VALIDATION] Using fallback (rule-based only): {fallback_result}")
        return fallback_result

class MainFlowIdentification(Event):
    user_query: str
    workflow_name: Optional[str]
    message: Optional[str] = None
    retry_count: int = 0

class ValidatedResponse(Event):
    response: str
    user_query: str
    workflow_name: Optional[str]
    retry_count: int = 0
    user_id: Optional[str] = None
    previous_context: Optional[dict] = None  # For follow-up validation

class ReclassificationRequest(Event):
    user_query: str
    previous_workflow: Optional[str]
    previous_response: str
    retry_count: int
    user_id: Optional[str] = None

class FlowIdentificationResult(Workflow):
    """
    Main workflow with response validation and automatic retry.
    
    Flow:
    1. classify_workflow: Identifies which workflow to use
    2. execute_workflow: Runs the selected workflow and returns ValidatedResponse
    3. validate_response: Validates the response (LLM + rule-based)
       - If valid → StopEvent (return to user)
       - If invalid and retries available → ReclassificationRequest
    4. reclassify_workflow: Re-classifies with failure context, excludes previous workflow
       - Returns MainFlowIdentification → goes back to execute_workflow
    """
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
    async def execute_workflow(self, ev: MainFlowIdentification) -> ValidatedResponse:
        logger.info(f"[EXECUTE] ===== Execute Workflow Step Called =====")
        logger.info(f"[EXECUTE] Workflow Name: {ev.workflow_name}, Retry Count: {ev.retry_count}")
        workflow_name = ev.workflow_name
        user_query = ev.user_query
        message = ev.message
        retry_count = ev.retry_count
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
                response = "I couldn't find previous context to explain. Please provide more details."
                # This is explicitly a follow-up, so mark it
                is_followup, followup_context = is_followup_question(user_query, user_id)
                return ValidatedResponse(
                    response=response,
                    user_query=user_query,
                    workflow_name=workflow_name,
                    retry_count=retry_count,
                    user_id=user_id,
                    previous_context=followup_context if is_followup else None
                )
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
            # Check if this is a follow-up question
            is_followup, followup_context = is_followup_question(user_query, user_id)
            return ValidatedResponse(
                response=explanation,
                user_query=user_query,
                workflow_name=workflow_name,
                retry_count=retry_count,
                user_id=user_id,
                previous_context=followup_context if is_followup else None
            )

        if workflow_name is None:
            # Record the message as a response for continuity
            add_context(user_id, user_query, str(message))
            # Check if this is a follow-up question
            is_followup, followup_context = is_followup_question(user_query, user_id)
            return ValidatedResponse(
                response=str(message),
                user_query=user_query,
                workflow_name=None,
                retry_count=retry_count,
                user_id=user_id,
                previous_context=followup_context if is_followup else None
            )

        selected_workflow = self.workflows.get(workflow_name)

        if selected_workflow:
            try:
                result_event = await selected_workflow.run(query=effective_query)
                print(result_event)
                # Extract response string from result_event
                if hasattr(result_event, 'result'):
                    response = str(result_event.result)
                else:
                    response = str(result_event)
                # Persist Q/A in memory for follow-up queries (will be done after validation)
                logger.info(f"[EXECUTE] Workflow '{workflow_name}' completed. Response length: {len(response)}")
                
                # Check if this is a follow-up question and get previous context
                is_followup, followup_context = is_followup_question(user_query, user_id)
                
                return ValidatedResponse(
                    response=response,
                    user_query=user_query,
                    workflow_name=workflow_name,
                    retry_count=retry_count,
                    user_id=user_id,
                    previous_context=followup_context if is_followup else None
                )
            except Exception:
                safe_message = "Sorry, something went wrong while processing your request. Please try again."
                try:
                    add_context(user_id, user_query, safe_message)
                except Exception:
                    pass
                # Check if this is a follow-up question
                is_followup, followup_context = is_followup_question(user_query, user_id)
                return ValidatedResponse(
                    response=safe_message,
                    user_query=user_query,
                    workflow_name=workflow_name,
                    retry_count=retry_count,
                    user_id=user_id,
                    previous_context=followup_context if is_followup else None
                )
        else:
            # Check if this is a follow-up question
            is_followup, followup_context = is_followup_question(user_query, user_id)
            return ValidatedResponse(
                response="Sorry, something went wrong. Please try again.",
                user_query=user_query,
                workflow_name=None,
                retry_count=retry_count,
                user_id=user_id,
                previous_context=followup_context if is_followup else None
            )

    @step
    async def validate_response(self, ev: ValidatedResponse) -> StopEvent | ReclassificationRequest:
        """
        Validates the agent response against the user query.
        If it's a follow-up question, also validates that the workflow and response are appropriate.
        Returns StopEvent if valid, or ReclassificationRequest if validation fails and retries available.
        """
        response = ev.response
        user_query = ev.user_query
        workflow_name = ev.workflow_name
        retry_count = ev.retry_count
        user_id = ev.user_id
        previous_context = ev.previous_context
        
        logger.info(f"[VALIDATION] ===== Validation Step Called =====")
        logger.info(f"[VALIDATION] Workflow: {workflow_name}, Retry Count: {retry_count}")
        logger.info(f"[VALIDATION] User Query: {user_query[:100]}")
        logger.info(f"[VALIDATION] Response Length: {len(response)}")
        logger.info(f"[VALIDATION] Is Follow-up: {previous_context is not None}")
        
        # Check if this is a follow-up question
        is_followup, followup_context = is_followup_question(user_query, user_id)
        if is_followup and followup_context:
            logger.info(f"[VALIDATION] Detected follow-up question. Previous Q: {followup_context.get('question', '')[:100]}...")
            # Use the detected context if not already provided
            if not previous_context:
                previous_context = followup_context
        
        # Perform validation - if it's a follow-up, do specialized validation
        if previous_context:
            logger.info("[VALIDATION] Running follow-up validation...")
            is_valid = await validate_followup_response_async(
                self.llm,
                current_question=user_query,
                previous_question=previous_context.get("question", ""),
                previous_answer=previous_context.get("answer", ""),
                workflow_name=workflow_name or "",
                agent_response=response
            )
            # Also do regular validation as a secondary check
            if is_valid:
                regular_valid = await validate_response_async(self.llm, user_query, response)
                is_valid = is_valid and regular_valid
        else:
            # Regular validation for non-follow-up questions
            is_valid = await validate_response_async(self.llm, user_query, response)
        
        if is_valid:
            # Validation passed - persist to memory and return
            logger.info(f"[VALIDATION] ✓ Validation PASSED - Returning response to user")
            try:
                add_context(user_id, user_query, response)
            except Exception:
                pass
            return StopEvent(result=response)
        else:
            # Validation failed
            logger.warning(f"[VALIDATION] ✗ Validation FAILED - Workflow: {workflow_name}, Retry Count: {retry_count}")
            if retry_count < 2:
                # Can retry - request reclassification
                logger.info(f"[VALIDATION] → Requesting reclassification (attempt {retry_count + 1}/2)")
                return ReclassificationRequest(
                    user_query=user_query,
                    previous_workflow=workflow_name,
                    previous_response=response,
                    retry_count=retry_count + 1,
                    user_id=user_id
                )
            else:
                # Max retries reached - return the best response we have
                logger.warning(f"[VALIDATION] Max retries ({retry_count}) reached - Returning best available response")
                try:
                    add_context(user_id, user_query, response)
                except Exception:
                    pass
                return StopEvent(result=response)

    @step
    async def reclassify_workflow(self, ev: ReclassificationRequest) -> MainFlowIdentification:
        """
        Re-classifies the workflow with context about the failed attempt.
        Excludes the previously tried workflow from consideration.
        """
        user_query = ev.user_query
        previous_workflow = ev.previous_workflow
        previous_response = ev.previous_response
        retry_count = ev.retry_count
        user_id = ev.user_id
        
        logger.info(f"[RECLASSIFY] ===== Reclassification Step Called =====")
        logger.info(f"[RECLASSIFY] Previous Workflow: {previous_workflow}")
        logger.info(f"[RECLASSIFY] Retry Count: {retry_count}")
        logger.info(f"[RECLASSIFY] Previous Response: {previous_response[:200]}...")
        
        # Build enhanced prompt with failure context
        excluded_workflows = [previous_workflow] if previous_workflow else []
        excluded_list = ", ".join(excluded_workflows) if excluded_workflows else "none"
        
        # Extract the base query for classification
        effective_query = build_effective_query_fast(user_query, user_id)
        
        # Check if this is a follow-up question
        is_followup, followup_context = is_followup_question(user_query, user_id)
        followup_context_str = ""
        if is_followup and followup_context:
            followup_context_str = f"""
        FOLLOW-UP QUESTION CONTEXT:
        - This is a follow-up to: "{followup_context.get('question', '')[:150]}..."
        - Previous answer was: "{followup_context.get('answer', '')[:200]}..."
        - The selected workflow MUST be appropriate for handling this follow-up question in context.
        - Consider that the user is asking about something related to the previous question.
        """
        
        # Build enhanced prompt with failure context
        base_prompt = WORKFLOW_PROMPT_TEMPLATE2.format(user_query=effective_query)
        enhanced_prompt = f"""
        {base_prompt}
        
        IMPORTANT CONTEXT:
        - A previous attempt was made using workflow: {previous_workflow or 'None'}
        - The previous response was: "{previous_response[:200]}..."
        - This response did not adequately answer the user's query.
        - You MUST select a DIFFERENT workflow from the previous attempt.
        - Do NOT select any of these workflows: {excluded_list}
        {followup_context_str}
        Re-analyze the user query and select the most appropriate workflow, ensuring it is different from the previous attempt.
        """
        
        # Re-classify with enhanced context
        try:
            workflow_name = (await self.llm.acomplete(enhanced_prompt)).text.strip()
        except Exception:
            # Fallback: try to find a different workflow
            workflow_name = None
        
        # Validate the new workflow is different and exists
        if workflow_name in self.workflows and workflow_name != previous_workflow:
            logger.info(f"[RECLASSIFY] ✓ Selected new workflow: {workflow_name}")
            return MainFlowIdentification(
                workflow_name=workflow_name,
                user_query=effective_query,
                retry_count=retry_count
            )
        else:
            # Try to find an alternative workflow
            logger.warning(f"[RECLASSIFY] LLM-selected workflow '{workflow_name}' is invalid or same as previous. Finding alternative...")
            alternative_workflows = [name for name in self.workflows.keys() 
                                   if name != previous_workflow and name in self.workflows]
            if alternative_workflows:
                # Use first available alternative
                workflow_name = alternative_workflows[0]
                logger.info(f"[RECLASSIFY] ✓ Selected alternative workflow: {workflow_name}")
                return MainFlowIdentification(
                    workflow_name=workflow_name,
                    user_query=effective_query,
                    retry_count=retry_count
                )
            else:
                # No alternatives available
                logger.error(f"[RECLASSIFY] ✗ No alternative workflows available")
                return MainFlowIdentification(
                    workflow_name=None,
                    user_query=effective_query,
                    message="I've tried multiple approaches but couldn't find a suitable response. Could you rephrase your question?",
                    retry_count=retry_count
                )

# def build_workflow() -> FlowIdentificationResult:
#     return FlowIdentificationResult(llm=llm, timeout=600000.0)

while True:
    async def main():
        w = FlowIdentificationResult(llm, timeout=6000, verbose=False)
        
        result = await w.run(query=input("Enter Your Questions :"))
        
        print(str(result))

# To run the main function, use asyncio.run()
    asyncio.run(main())








