import json
import re
from textwrap import dedent
from typing import Any, Dict, List
from llama_index.core.workflow import Event, StartEvent, StopEvent, Workflow, step
from .database_confi import llm, get_table_schema, execute_sql_query, load_user_context
from tools.functions import decodeJwt
from tools.spc_rules import analyze_spc_rules

INSTRUCTION_PROMPT = dedent("""
You evaluate inline QC inspection data against Nelson's 8 SPC rules.
CRITICAL - DO NOT EXPOSE TECHNICAL DETAILS:
- Do NOT explain internal steps (fetch tenant, schema, etc.)
- Do NOT show tool names or SQL text
- Replace any query details with "[Query executed successfully]"
""")

WORKFLOW_HELP = dedent("""
Workflow:
1) Check last five interactions. Prefer answering from prior context when possible.
2) Augment/Rewrite user intent: expand abbreviations, clarify machine/part/date, keep previous filters for follow-ups.
3) Always resolve tenant and filter by it internally.
4) Always check table schema internally before querying.
5) Build internal query in the exact format and execute it.
6) Convert results to compact JSON. Compute center_line = COALESCE(reference_value, spon_mean_c, x_bar) and sigma ≈ (ucl-lcl)/6.
7) Evaluate Nelson's rules using the analyzer.
8) Craft an operator-friendly explanation with rules triggered, window, and recommended follow-ups.
Security: never expose schema/table/columns/SQL. If asked, decline politely.
""")

SELECT_TEMPLATE = dedent("""
SELECT 
    datetime,
    machineid,
    part_name,
    x_bar,
    spon_mean_c,
    reference_value,
    usl_lsl,
    flag,
    split_part(usl_lsl, '/', 1)::float AS ucl,
    split_part(usl_lsl, '/', 2)::float AS lcl
FROM cnc.inline_qc_inspection
WHERE "tenantId" = '{tenant}'
  AND machineid = '{machineid}'
  {part_clause}
  AND datetime BETWEEN '{from_date}' AND '{to_date}';
""").strip()

class JwtDecode(Event):
    tenant_id : str
    user_query : str 
    user_id : str
    role : str

class ParsedFilters(Event):
    machineid: str
    part_name: str | None
    from_date: str
    to_date: str
    history_used: bool
    user_query: str
    tenant_id: str | None
    user_id : str | None

class SPCResult(Event):
    result: Dict[str, Any]
    filters: Dict[str, Any]

class SPCRulesFlow(Workflow):
    def __init__(self, llm, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.llm = llm

    @step
    async def getTenant(self, ev: StartEvent) -> JwtDecode:
        user_query = ev.query
        # Extract the user question (everything before the token keyword)
        user_ques = user_query[:user_query.find("token:")].strip()
        token_keyword = "token:"
        if token_keyword in user_query:
            token_start = user_query.find(token_keyword) + len(token_keyword)
            token_start = user_query.find("'", token_start) + 1
            token_end = user_query.find("'", token_start)
            token = user_query[token_start:token_end]
            decoded_token = decodeJwt(token)
            tenant_id = decoded_token.get("V2tenant")
            user_id = decoded_token.get("user_id")
            role = decoded_token.get("role")
            return JwtDecode(user_query=user_ques, tenant_id=tenant_id, user_id=user_id, role=role)
        else:
            return JwtDecode(user_query=user_ques, tenant_id=None, user_id=None, role=None)

    @step
    async def parse_filters(self, ev: JwtDecode) -> ParsedFilters:
        """
        Use history to infer missing filters; then ask LLM to normalize filters.
        """
        user_query = ev.user_query
        user_id = ev.user_id
        tenant_id = ev.tenant_id
        chat_history = load_user_context(user_id)
        recent = chat_history[:5] if chat_history else []
        history_used = False
        previous_question = recent[0]["question"] if recent else ""
        previous_answer = recent[0]["answer"] if recent else ""

        extraction_prompt = dedent(f"""
        {INSTRUCTION_PROMPT}
        {WORKFLOW_HELP}
        Your task: Extract normalized filter parameters from the user's request.
        - Maintain consistency with last request if this looks like a follow-up.
        - If dates are missing, infer a reasonable short window like the last 7 days.
        - All dates must be 'YYYY-MM-DD'.
        - part_name is optional; return null if not provided.
        - machineid is required.
        Return ONLY compact JSON, no commentary.

        Previous question: {previous_question}
        Previous answer: {previous_answer}

        Current request: {user_query}
        JSON schema:
        {{
          "machineid": "string",
          "part_name": "string or null",
          "from_date": "YYYY-MM-DD",
          "to_date": "YYYY-MM-DD",
          "history_used": true
        }}
        """)
        extracted = (await self.llm.acomplete(extraction_prompt)).text.strip()
        extracted = re.sub(r"```(?:json)?", "", extracted).replace("```", "").strip()
        try:
            data = json.loads(extracted)
            history_used = bool(data.get("history_used", False))
            return ParsedFilters(
                machineid=str(data["machineid"]),
                part_name=data.get("part_name"),
                from_date=data["from_date"],
                to_date=data["to_date"],
                history_used=history_used,
                user_query=user_query,
                tenant_id=tenant_id,
                user_id=user_id,
            )
        except Exception:
            # Safe fallback: try to parse machine id as any token like VMC\d+ in text; default to today range
            mid = "UNKNOWN"
            m = re.search(r"(?:machine\s*id|machineid|machine)\s*[:=]?\s*([A-Za-z0-9_-]+)", user_query, re.I)
            if m:
                mid = m.group(1)
            return ParsedFilters(
                machineid=mid,
                part_name=None,
                from_date="2024-01-01",
                to_date="2099-12-31",
                history_used=False,
                user_query=user_query,
                tenant_id=tenant_id,
                user_id=user_id,
            )

    @step
    async def run_query(self, ev: ParsedFilters) -> SPCResult:
        # Security prechecks (schema retrieved internally; never exposed)
        _ = get_table_schema(table_name="inline_qc_inspection", table_schema="cnc")
        part_clause = ""
        if ev.part_name:
            # Avoid single quotes issues
            safe_part = ev.part_name.replace("'", "''")
            part_clause = f"AND part_name LIKE '%{safe_part}%'"
        sql = SELECT_TEMPLATE.format(
            tenant=ev.tenant_id or "",
            machineid=ev.machineid,
            part_clause=f"  {part_clause}" if part_clause else "",
            from_date=ev.from_date,
            to_date=ev.to_date,
        )
        # Execute the SQL safely via shared executor
        data = execute_sql_query(sql)
        # Build compact list as required
        compact: List[Dict[str, Any]] = []
        for r in data if isinstance(data, list) else []:
            center_line = r.get("reference_value") or r.get("spon_mean_c") or r.get("x_bar")
            ucl = r.get("ucl")
            lcl = r.get("lcl")
            entry = {
                "datetime": r.get("datetime"),
                "machineid": r.get("machineid"),
                "part_name": r.get("part_name"),
                "x_bar": r.get("x_bar"),
                "ucl": ucl,
                "lcl": lcl,
                "spon_mean_c": r.get("spon_mean_c"),
                "reference_value": r.get("reference_value"),
                "center_line": center_line,
                "sigma": (float(ucl) - float(lcl)) / 6.0 if (ucl is not None and lcl is not None) else None,
            }
            compact.append(entry)
        analysis = analyze_spc_rules(compact) if compact else {"error": "No data in selected window"}
        return SPCResult(result=analysis, filters={
            "machineid": ev.machineid,
            "part_name": ev.part_name,
            "from_date": ev.from_date,
            "to_date": ev.to_date
        })

    @step
    async def summarize(self, ev: SPCResult) -> StopEvent:
        analysis = ev.result
        filters = ev.filters
        # Build an operator-friendly explanation (never leak technical details)
        prompt = dedent(f"""
        {INSTRUCTION_PROMPT}
        {WORKFLOW_HELP}
        You are given SPC rule evaluations as JSON (safe to disclose): {json.dumps(analysis)}
        Compose a brief, shop-floor friendly message:
        - Start with filters used (machine id, optional part name, date range).
        - If there are triggered rules, list them as bullets in severity order with short reason and action.
        - Map to timestamps when possible.
        - If nothing triggered, reassure stability but mention sample size limits.
        - Do NOT include any internal query text. If you need to reference the query, write: "[Query executed successfully]".
        Keep it concise.
        """)
        summary = (await self.llm.acomplete(prompt)).text.strip()
        return StopEvent(result=summary)






