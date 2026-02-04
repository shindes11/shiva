from sqlalchemy import text
from llama_index.core.workflow import (
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)
from typing import Optional, Any, List, Dict
import json
from datetime import date, datetime
from uuid import UUID

try:
    from .database_confi import llm, get_database_connection, execute_sql_query
except ImportError:
    from agents.database_confi import llm, get_database_connection, execute_sql_query

try:
    from .database_confi import get_table_schema
except ImportError:
    from agents.database_confi import get_table_schema

try:
    from .database_confi import load_user_context
except ImportError:
    from agents.database_confi import load_user_context

try:
    from .database_confi import embed_model  # not strictly needed; kept for parity
except ImportError:
    embed_model = None

try:
    from ..memory import get_recent_context
except Exception:
    from memory import get_recent_context

try:
    from .database_confi import llm
except Exception:
    pass

try:
    from ..tools.functions import decodeJwt
except Exception:
    from tools.functions import decodeJwt

try:
    # Web reader (best-effort; optional)
    from llama_index.readers.web import SimpleWebPageReader
except Exception:
    SimpleWebPageReader = None

try:
    import requests
except Exception:
    requests = None


class JwtDecode(Event):
    tenant_id: Optional[str]
    user_query: str
    user_id: Optional[str]
    role: Optional[str]


class ToolContext(Event):
    user_query: str
    user_id: Optional[str]
    tenant_id: Optional[str]
    parsed: Dict[str, Any]


class ToolList(Event):
    user_query: str
    user_id: Optional[str]
    tenant_id: Optional[str]
    parsed: Dict[str, Any]
    tools_from_table: List[Dict[str, Any]]  # List of {insert, tool_station_number, machineid, ...}


class ToolStandards(Event):
    user_query: str
    user_id: Optional[str]
    tenant_id: Optional[str]
    parsed: Dict[str, Any]
    tools_from_table: List[Dict[str, Any]]
    standards: Dict[str, Any]  # Standards for each insert found


class TableValues(Event):
    user_query: str
    user_id: Optional[str]
    parsed: Dict[str, Any]
    standards: Dict[str, Any]
    table_values: Dict[str, Any]


class ToolExpertFlow(Workflow):
    def __init__(self, llm, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.llm = llm
        self.tavily_api_key = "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"
    
    def _to_json_snippet(self, obj: Any, limit: int = 4000) -> str:
        try:
            text = json.dumps(obj, default=str)
        except Exception:
            try:
                # Fallback: manual conversion for common non-serializable objects
                if isinstance(obj, (UUID, date, datetime)):
                    text = str(obj)
                else:
                    text = str(obj)
            except Exception:
                text = "<unserializable>"
        if len(text) > limit:
            return text[:limit] + "..."
        return text

    @step
    async def getTenant(self, ev: StartEvent) -> JwtDecode:
        user_query = ev.query
        user_ques = user_query[:user_query.find("token:")].strip()
        token_keyword = "token:"
        if token_keyword in user_query:
            token_start = user_query.find(token_keyword) + len(token_keyword)
            token_start = user_query.find("'", token_start) + 1
            token_end = user_query.find("'", token_start)
            token = user_query[token_start:token_end]
            decoded_token = decodeJwt(token)
            tenant_id = decoded_token.get("V2tenant") if decoded_token else None
            user_id = decoded_token.get("user_id") if decoded_token else None
            role = decoded_token.get("role") if decoded_token else None
            return JwtDecode(user_query=user_ques, tenant_id=tenant_id, user_id=user_id, role=role)
        else:
            return JwtDecode(user_query=user_ques, tenant_id=None, user_id=None, role=None)

    @step
    async def parse_tool_request(self, ev: JwtDecode) -> ToolContext:
        user_query = ev.user_query
        user_id = ev.user_id
        tenant_id = ev.tenant_id
        # Use LLM to extract likely tool identifiers/material/operation for web search and table filtering
        prompt = f"""
                Extract structured tool request details from the user's query. Return JSON only.

                User query: "{user_query}"
                Fields:
                - "tool_num": string or empty (e.g., "T0101", "T0202")
                - "insert": string or empty (e.g., "SOMX 070305-DT-IC908", "TNMG 160404")
                - "operation": string or empty (e.g., "drilling", "turning", "boring")
                - "material": string or empty
                - "machineid": string or empty (e.g., "C42", "VMC09")
                - "part_id": string or empty (e.g., "(MR NUT-002)")

                IMPORTANT: Extract machineid and part_id if mentioned in the query. These are critical for finding tool data.
                """
        try:
            raw = (await self.llm.acomplete(prompt)).text.strip()
            raw = raw.replace("```json", "").replace("```", "").strip()
            parsed = json.loads(raw)
            print(f"[DEBUG] parse_tool_request - parsed: {parsed}")
        except Exception as e:
            print(f"[ERROR] parse_tool_request failed: {e}")
            parsed = {"tool_num": "", "insert": "", "operation": "", "material": "", "machineid": "", "part_id": ""}
        return ToolContext(user_query=user_query, user_id=user_id, tenant_id=tenant_id, parsed=parsed)

    @step
    async def fetch_tools_from_table(self, ev: ToolContext) -> ToolList:
        """First query tool_life_live_status to find which inserts are used for the machine/part."""
        parsed = ev.parsed
        tenant_id = ev.tenant_id
        print(f"[DEBUG] fetch_tools_from_table - tenant_id: {tenant_id}, parsed: {parsed}")
        tools_from_table = self._query_tool_life_live_status(tenant_id, parsed)
        print(f"[DEBUG] fetch_tools_from_table - found {len(tools_from_table)} tools")
        if tools_from_table:
            print(f"[DEBUG] Sample tool: {tools_from_table[0] if tools_from_table else 'None'}")
        return ToolList(
            user_query=ev.user_query,
            user_id=ev.user_id,
            tenant_id=tenant_id,
            parsed=parsed,
            tools_from_table=tools_from_table
        )

    def _search_with_tavily(self, insert_name: str, user_query: str, operation: str = "", material: str = "") -> str:
        """
        Search the web using Tavily API to fetch tool information.
        Optimized for latency: shallow search, low timeout, small payload.
        """
        if not requests:
            # Fall back if HTTP client is not available
            return self._fetch_urls_from_llm_fallback(insert_name, user_query, operation, material)
        
        try:
            insert_name = insert_name.strip()
            # Build a focused search query for tool standards
            if insert_name:
                search_query = f"{insert_name} tool standards tool life RPM feed rate"
            else:
                search_query = f"{user_query} tool standards tool life RPM feed rate"
            
            # Add context if available
            context_bits = " ".join([b for b in [operation, material] if b]).strip()
            if context_bits:
                search_query += f" {context_bits}"
            
            # Tavily API endpoint
            url = "https://api.tavily.com/search"
            
            # Use basic search, fewer results, and shorter timeout to reduce latency
            payload = {
                "api_key": self.tavily_api_key,
                "query": search_query,
                "search_depth": "basic",
                "max_results": 3,
                "include_answer": True,
                "include_domains": [],
                "include_raw_content": False,
            }
            
            headers = {
                "Content-Type": "application/json"
            }
            
            # Tight timeout – we prefer to fail fast rather than block the whole flow
            response = requests.post(url, json=payload, headers=headers, timeout=8)
            response.raise_for_status()
            
            data = response.json()
            
            # Prefer compact AI answer if present
            if data.get("answer"):
                text = data["answer"]
            else:
                # Fallback: concatenate top 1–2 snippets only
                parts = []
                for result in data.get("results", [])[:2]:
                    content = result.get("content") or ""
                    if content:
                        parts.append(content)
                text = "\n".join(parts)
            
            # Limit content length aggressively to keep LLM prompt small
            if len(text) > 1200:
                text = text[:1200] + "... [truncated]"
            return text
            
        except requests.exceptions.RequestException:
            # Network / timeout issues → graceful fallback
            return self._fetch_urls_from_llm_fallback(insert_name, user_query, operation, material)
        except Exception:
            # Any other error → fallback
            return self._fetch_urls_from_llm_fallback(insert_name, user_query, operation, material)
    
    def _fetch_urls_from_llm_fallback(self, insert_name: str, user_query: str, operation: str = "", material: str = "") -> str:
        """
        Fallback method: Use LLM to fetch URLs and read pages if Tavily is unavailable.
        """
        try:
            insert_name = insert_name.strip()
            # Build a focused search directive: insert is treated as tool name
            if insert_name:
                focus = f'Insert/tool name: "{insert_name}"'
            else:
                focus = f'User query: "{user_query}"'
            context_bits = " ".join([b for b in [operation, material] if b]).strip()
            prompt = f"""
                Propose up to 3 authoritative URLs that describe STANDARD TOOL LIFE and RECOMMENDED RPM / FEED RATES for the SPECIFIC TOOL below.
                Only include highly relevant manufacturer pages, datasheets, or credible machining references.

                Focus:
                - {focus}
                - Operation/material (if any): {context_bits if context_bits else "N/A"}

                Return ONLY a JSON array of strings (URLs). No extra text.
                """
            raw = self.llm.complete(prompt).text.strip()
            raw = raw.replace("```json", "").replace("```", "").strip()
            urls = json.loads(raw)
            if isinstance(urls, list):
                urls = [u for u in urls if isinstance(u, str)][:3]
                return self._read_pages(urls)
        except Exception as e:
            print(f"[ERROR] Fallback URL fetching failed: {e}")
        return ""

    def _read_pages(self, urls: List[str]) -> str:
        """
        Fallback method to read pages when Tavily is not available.
        """
        texts: List[str] = []
        if not urls:
            return ""
        if SimpleWebPageReader is None:
            return ""
        try:
            docs = SimpleWebPageReader(html_to_text=True).load_data(urls)
            for d in docs:
                if hasattr(d, "text"):
                    texts.append(d.text)
        except Exception:
            return ""
        return "\n\n".join(texts)[:15000]

    @step
    async def fetch_web_standards(self, ev: ToolList) -> ToolStandards:
        """Fetch web standards for each insert found in the table."""
        parsed = ev.parsed
        tools_from_table = ev.tools_from_table
        print(f"[DEBUG] fetch_web_standards - tools_from_table count: {len(tools_from_table)}")
        
        # Extract unique inserts from the table
        inserts_found = []
        seen = set()
        for tool in tools_from_table:
            insert_val = (tool.get("insert") or "").strip()
            if insert_val and insert_val.lower() not in seen:
                inserts_found.append(insert_val)
                seen.add(insert_val.lower())
        
        print(f"[DEBUG] fetch_web_standards - unique inserts found: {inserts_found}")
        
        # If no inserts found in table, fall back to parsed insert or tool_num
        if not inserts_found:
            if parsed.get("insert"):
                inserts_found = [parsed["insert"]]
                print(f"[DEBUG] fetch_web_standards - using parsed insert: {inserts_found}")
            elif parsed.get("tool_num"):
                inserts_found = [parsed["tool_num"]]
                print(f"[DEBUG] fetch_web_standards - using parsed tool_num: {inserts_found}")
            else:
                print("[WARNING] fetch_web_standards - no inserts found in table or parsed query")
        
        # Fetch standards for each insert (limit to reduce latency)
        all_standards = {}
        operation = (parsed.get("operation") or "").strip()
        material = (parsed.get("material") or "").strip()
        
        if not inserts_found:
            # If still no inserts, return empty standards but continue workflow
            print("[WARNING] No inserts to fetch standards for")
            return ToolStandards(
                user_query=ev.user_query,
                user_id=ev.user_id,
                tenant_id=ev.tenant_id,
                parsed=parsed,
                tools_from_table=tools_from_table,
                standards={}
            )
        
        for insert_name in inserts_found[:3]:  # Limit to 3 inserts to avoid too many web calls
            print(f"[DEBUG] Fetching standards for insert: {insert_name}")
            # Use Tavily API to search for tool information
            corpus = self._search_with_tavily(insert_name, ev.user_query, operation, material)
            # Focus corpus around the insert name
            focused_corpus = corpus
            if corpus and insert_name:
                lc = corpus.lower()
                li = insert_name.lower()
                snippets = []
                start = 0
                window = 600
                while True:
                    idx = lc.find(li, start)
                    if idx == -1:
                        break
                    s = max(0, idx - window // 2)
                    e = min(len(corpus), idx + window // 2)
                    snippets.append(corpus[s:e])
                    start = idx + len(li)
                if snippets:
                    focused_corpus = "\n...\n".join(snippets)
            
            extract_prompt = f"""
                    You are given web text (may be empty) about cutting tools. Extract standards for THE SPECIFIC INSERT/TOOL in a compact JSON.
                    If you are unsure, infer reasonable typical ranges based on general machining references.
                    Return JSON only with fields:
                    {{
                    "standard_tool_life": {{"unit": "operations_or_time", "value_or_range": "e.g. 2500 holes or 30 min"}},
                    "rpm": {{"unit": "rpm", "value_or_range": "e.g. 1200-1800"}},
                    "feed_rate": {{"unit": "mm/min or ipm", "value_or_range": "e.g. 100-250"}},
                    "notes": "brief caveats"
                    }}

                    CRITICAL: Extract values for THIS EXACT INSERT NAME: "{insert_name}"
                    - Treat "{insert_name}" as the tool/insert name and extract standards ONLY for this specific insert.
                    - Prefer manufacturer datasheets/spec pages if present in the text.

                    Web text (truncated):
                    {focused_corpus}
                    """
            try:
                raw = (await self.llm.acomplete(extract_prompt)).text.strip()
                raw = raw.replace("```json", "").replace("```", "").strip()
                std = json.loads(raw)
                all_standards[insert_name] = std
            except Exception:
                all_standards[insert_name] = {
                    "standard_tool_life": {"unit": "operations", "value_or_range": "unknown"},
                    "rpm": {"unit": "rpm", "value_or_range": "unknown"},
                    "feed_rate": {"unit": "mm/min", "value_or_range": "unknown"},
                    "notes": f"web extraction failed for {insert_name}",
                }
        
        return ToolStandards(
            user_query=ev.user_query,
            user_id=ev.user_id,
            tenant_id=ev.tenant_id,
            parsed=parsed,
            tools_from_table=tools_from_table,
            standards=all_standards
        )

    def _query_tool_life_live_status(self, tenant_id: Optional[str], parsed: Dict[str, Any]) -> List[Dict[str, Any]]:
        # universal.tool_life_live_status columns include: tool_station_number, insert, standard_tool_life,
        # set_max_tool_life, used_tool_life_count, remaining_tool_life, machineid, tenantId
        filters = []
        params: Dict[str, Any] = {}
        
        # Always filter by tenant if available (critical for multi-tenant)
        if tenant_id:
            filters.append('"tenantId" = :tenant_id')
            params["tenant_id"] = tenant_id
        
        # Optional filters from parsed query
        if parsed.get("insert"):
            filters.append("LOWER(insert) = LOWER(:insert)")
            params["insert"] = parsed["insert"]
        if parsed.get("machineid"):
            filters.append("machineid = :machineid")
            params["machineid"] = parsed["machineid"]
        if parsed.get("part_id"):
            # Note: part_id might not be in tool_life_live_status, but we can try if needed
            pass
        
        where_clause = f"WHERE {' AND '.join(filters)}" if filters else ""
        sql = f"""
            SELECT tool_station_number, insert, standard_tool_life, set_max_tool_life,
                   used_tool_life_count, remaining_tool_life, machineid, "tenantId"
            FROM universal.tool_life_live_status
            {where_clause}
            ORDER BY tool_station_number
            LIMIT 50
        """
        try:
            print(f"[DEBUG] _query_tool_life_live_status - SQL: {sql}")
            print(f"[DEBUG] _query_tool_life_live_status - params: {params}")
            engine = get_database_connection()
            if not engine:
                print("[ERROR] Failed to get database connection")
                return []
            with engine.connect() as conn:
                res = conn.execute(text(sql), params).mappings().all()
                rows = [dict(r) for r in res]
                print(f"[DEBUG] _query_tool_life_live_status - returned {len(rows)} rows")
                return rows
        except Exception as e:
            print(f"[ERROR] _query_tool_life_live_status failed: {e}")
            import traceback
            traceback.print_exc()
            return []

    def _query_gcode_tools_recent(self, tenant_id: Optional[str], parsed: Dict[str, Any]) -> List[Dict[str, Any]]:
        # cnc.ft_gcode_tools has tool_info JSON; we will fetch recent records for the machine/part optionally
        filters = []
        params: Dict[str, Any] = {}
        if parsed.get("machineid"):
            filters.append("machineid = :machineid")
            params["machineid"] = parsed["machineid"]
        if parsed.get("part_id"):
            filters.append("part_id = :part_id")
            params["part_id"] = parsed["part_id"]
        if tenant_id:
            filters.append("tenantid = :tenant_id")
            params["tenant_id"] = tenant_id
        where_clause = f"WHERE {' AND '.join(filters)}" if filters else ""
        sql = f"""
            SELECT date, machineid, part_id, tool_info
            FROM cnc.ft_gcode_tools
            {where_clause}
            ORDER BY gcode_end_ts DESC NULLS LAST
            LIMIT 10
        """
        try:
            engine = get_database_connection()
            with engine.connect() as conn:
                res = conn.execute(text(sql), params).mappings().all()
                # print(res)
                return [dict(r) for r in res]
        except Exception:
            return []

    @step
    async def fetch_table_values(self, ev: ToolStandards) -> TableValues:
        parsed = ev.parsed
        tenant_id = ev.tenant_id
        # Fetch full table data for comparison (tool_life_live_status already fetched, but get gcode_tools)
        gcode_rows = self._query_gcode_tools_recent(tenant_id, parsed)
        table_values = {
            "tool_life_live_status": ev.tools_from_table,  # Use the tools already fetched
            "gcode_tools": gcode_rows,
        }
        return TableValues(
            user_query=ev.user_query,
            user_id=ev.user_id,
            parsed=parsed,
            standards=ev.standards,
            table_values=table_values,
        )

    @step
    async def compare_and_recommend(self, ev: TableValues) -> StopEvent:
        standards = ev.standards  # Dict keyed by insert name
        print(f"[DEBUG] compare_and_recommend - standards keys: {list(standards.keys())}")
        print(f"[DEBUG] compare_and_recommend - standards: {standards}")
        parsed = ev.parsed
        table_values = ev.table_values
        tool_life_rows = table_values.get('tool_life_live_status', [])
        gcode_rows = table_values.get('gcode_tools', [])
        
        print(f"[DEBUG] compare_and_recommend - tool_life_rows count: {len(tool_life_rows)}")
        print(f"[DEBUG] compare_and_recommend - gcode_rows count: {len(gcode_rows)}")
        
        # Check if we have any data at all
        if not tool_life_rows and not gcode_rows:
            return StopEvent(result="No tool data found in the database for the specified machine/part. Please verify the machine ID and part ID in your query.")
        
        if not standards:
            return StopEvent(result="I found tool data in the database, but was unable to fetch web standards for comparison. Here's what I found:\n\n" + 
                           self._to_json_snippet(tool_life_rows[:5]) + 
                           "\n\nPlease provide more specific tool/insert names to enable standard value comparison.")
        
        # Build compact JSON snippets to keep LLM prompt small (faster response)
        parsed_snippet = self._to_json_snippet(parsed, limit=800)
        standards_snippet = self._to_json_snippet(standards, limit=1500)
        tool_life_snippet = self._to_json_snippet(tool_life_rows[:8], limit=1200)
        gcode_snippet = self._to_json_snippet(gcode_rows[:3], limit=800)

        # Summarize/compare using LLM with an optimized, concise prompt.
        prompt = f"""
                You are a tool expert. Compare actual tool values from the database with standard values, then provide clear, concise recommendations.

                User query: "{ev.user_query}"
                Parsed tool hints (compact): {parsed_snippet}

                Standards from web (keyed by insert name, compact):
                {standards_snippet}

                tool_life_live_status (compact subset):
                {tool_life_snippet}

                tools_info (recent rows; tool_info is JSON from machining cycles, compact subset):
                {gcode_snippet}

                Tasks:
                1) For each insert found in tool_life_live_status, match it with its web standards (if available in the standards dict).
                2) Extract actual values: set_max_tool_life, used_tool_life_count, remaining_tool_life, and compare with standard_tool_life from web.
                3) If tool_info JSON exists, aggregate recent observed RPM and feed values for matching tool_num/insert.
                4) Compare observed RPM/feed with web standards; quantify deviations (e.g., percent difference).
                5) Provide pragmatic recommendations per insert (e.g., "For insert X: lower RPM 10-15%, increase feed within standard, reset tool life to standard").
                6) Keep it brief and actionable. If data is missing, say what is missing and proceed with what you have.
                7) Focus on inserts that show significant deviation from standards or have low remaining tool life.
                8) If no matching standards found for an insert, note that and provide recommendations based on table data alone.

                Respond in a concise format with clear bullets; keep response under 400 words.
                """
        try:
            result = (await self.llm.acomplete(prompt)).text.strip()
        except Exception as e:
            print(f"[ERROR] compare_and_recommend LLM call failed: {e}")
            result = "Unable to complete comparison at the moment. Please try again."
        return StopEvent(result=result)




