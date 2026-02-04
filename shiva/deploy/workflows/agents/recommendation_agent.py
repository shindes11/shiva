from .PR_gcode import PR_code
import asyncio
import json
import os
import concurrent.futures
import re
from llama_index.core.workflow import (
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)
from typing import Optional, List, Dict, Any, Tuple
from .database_confi import llm, get_database_connection , get_table_schema, execute_sql_query,load_user_context
from tools.functions import decodeJwt, process_raw_gcode_lines,getDowntimeCategorizationPareto
from sqlalchemy import create_engine, text 

try:
    import requests
except ImportError:
    requests = None 
def get_data_downtime_pareto(query):
    """
    Execute the SQL query and immediately analyze breakdowntime pareto.
    Args:
       query (str): The SQL query to be execute always take breakdown_time and downtime_subtype columns and take same column names.
    Returns:
        dict: The result of the pareto analysis.
    """
    restricted_keywords = ["information_schema", "pg_catalog", "table_schema", "table_name"]
    if any(keyword in query.lower() for keyword in restricted_keywords):
        return []

    try:
        engine = get_database_connection()
        with engine.connect() as connection:
            result = connection.execute(text(query)).mappings().all()
            data = [dict(row) for row in result]
            if not data:
                return "You have not provided any data to analyze. Please provide some data to analyze."
            analysis_result = getDowntimeCategorizationPareto(data)
            return analysis_result
    except Exception as e:
        return {"error": str(e)}



class JwtDecode(Event):
    tenant_id: Optional[str]
    user_query: str 
    user_id: Optional[str]
    role: Optional[str]
class RecommendationSQLEvent(Event):
    sql: str
    user_query: str
    downtime_sql:str
    machine_type_sql:str

class IdealValuesEvent(Event):
    sql: str
    user_query: str
    downtime_sql: str
    machine_type_sql: str
    machine_type_result: Any
    ideal_values: Dict[str, Any]
    result: Any
    downtime_result: Any
class RecommendationFlow(Workflow):
    def __init__(self, llm, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.llm = llm
        # Tavily API key for web search
        self.tavily_api_key = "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"
    
    def _search_single_machine_type(self, machine_type: str) -> Tuple[str, Any]:
        """
        Synchronous web search for a single machine type. Returns (machine_type, content).
        Optimized for speed with reduced timeout and data.
        """
        if not requests:
            return (machine_type, None)
        
        try:
            search_query = f"{machine_type} ideal OEE benchmark"
            url = "https://api.tavily.com/search"
            payload = {
                "api_key": self.tavily_api_key,
                "query": search_query,
                "search_depth": "basic",  # Changed from advanced to basic for speed
                "max_results": 2,  # Reduced to 2 for speed
                "include_answer": True,
                "include_domains": [],
                "include_raw_content": False,
            }
            
            headers = {"Content-Type": "application/json"}
            
            # Reduced timeout from 30s to 5s for faster failure
            response = requests.post(url, json=payload, headers=headers, timeout=5)
            response.raise_for_status()
            
            data = response.json()
            
            # Use AI answer if available (fastest), otherwise combine top results
            if data.get("answer"):
                content = data['answer']
            else:
                combined = []
                for result in data.get("results", [])[:1]:  # Only top 1 result for speed
                    if result.get("content"):
                        combined.append(result.get("content", ""))
                content = "\n".join(combined)
            
            # Limit content to 800 chars for faster processing
            if len(content) > 800:
                content = content[:800] + "..."
            
            return (machine_type, content)
            
        except Exception as e:
            print(f"[WARNING] Web search failed for {machine_type}: {e}")
            return (machine_type, None)
    
    async def _search_ideal_oee_values_async(self, machine_type: str) -> Tuple[str, Any]:
        """
        Async wrapper for web search. Returns (machine_type, content).
        """
        return await asyncio.to_thread(self._search_single_machine_type, machine_type)
    
    def _search_ideal_oee_values(self, machine_types: List[str]) -> Dict[str, Any]:
        """
        Search the web using Tavily API to fetch ideal OEE values and benchmarks for different machine types.
        Optimized for speed with parallel async searches and reduced data.
        """
        ideal_values = {}
        
        if not requests:
            return ideal_values
        
        unique_machine_types = list(set(machine_types)) if machine_types else []
        
        if not unique_machine_types:
            return ideal_values
        
        # Limit to 3 machine types and use async for parallel execution
        limited_types = unique_machine_types[:3]
        
        # Run searches in parallel using thread pool for speed
        try:
            # Use thread pool for parallel requests (requests library is blocking)
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                futures = {executor.submit(self._search_single_machine_type, mt): mt for mt in limited_types}
                
                # Wait for results with timeout
                for future in concurrent.futures.as_completed(futures, timeout=8):
                    try:
                        machine_type, content = future.result(timeout=1)
                        ideal_values[machine_type] = content
                    except concurrent.futures.TimeoutError:
                        print(f"[WARNING] Search timeout for {futures[future]}")
                        ideal_values[futures[future]] = None
                    except Exception as e:
                        print(f"[WARNING] Search failed: {e}")
                        ideal_values[futures[future]] = None
                
        except Exception as e:
            print(f"[WARNING] Parallel web search failed, using fallback: {e}")
            # Fallback: sequential search with timeout
            for machine_type in limited_types:
                try:
                    search_query = f"{machine_type} ideal OEE benchmark"
                    url = "https://api.tavily.com/search"
                    payload = {
                        "api_key": self.tavily_api_key,
                        "query": search_query,
                        "search_depth": "basic",
                        "max_results": 2,
                        "include_answer": True,
                    }
                    response = requests.post(url, json=payload, timeout=5)
                    if response.status_code == 200:
                        data = response.json()
                        ideal_values[machine_type] = data.get("answer", "")[:1000] if data.get("answer") else None
                except:
                    ideal_values[machine_type] = None
        
        return ideal_values
    
    def _extract_machine_types(self, machine_type_result: Any) -> List[str]:
        """
        Extract machine type names from the SQL query result.
        """
        machine_types = []
        
        if not machine_type_result:
            return machine_types
        
        try:
            # Handle different result formats
            if isinstance(machine_type_result, list):
                for row in machine_type_result:
                    if isinstance(row, dict):
                        # Look for machine_type_name or similar keys
                        for key in ['machine_type_name', 'machine_type', 'type_name', 'type']:
                            if key in row and row[key]:
                                machine_types.append(str(row[key]).strip())
                                break
                    elif isinstance(row, (list, tuple)) and len(row) > 1:
                        # Assume second element is machine type
                        machine_types.append(str(row[1]).strip())
            elif isinstance(machine_type_result, dict):
                # Single result
                for key in ['machine_type_name', 'machine_type', 'type_name', 'type']:
                    if key in machine_type_result and machine_type_result[key]:
                        machine_types.append(str(machine_type_result[key]).strip())
                        break
        except Exception as e:
            print(f"[ERROR] Error extracting machine types: {e}")
        
        return machine_types
   
    @step
    async def getTenant(self, ev :StartEvent) -> JwtDecode:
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
            return JwtDecode(user_query=user_ques, tenant_id=tenant_id,user_id=user_id,role=role)
        else:
            # Handle the case where "token:" is not present in the user query
            return JwtDecode(user_query=user_ques, tenant_id=None,user_id=None,role=None)
    @step
    async def generate_sql(self, ev: JwtDecode) -> StopEvent| RecommendationSQLEvent :
        user_query = ev.user_query
        keywords = ["pr56", "pr 56"]
        if any(keyword in user_query.lower() for keyword in keywords):
            print("Calling PR 56")
            Gcode = f"```gcode\n{PR_code}\n```"
            return StopEvent(result=Gcode)
        v2tenant = ev.tenant_id
        user_id = ev.user_id
        role = ev.role
        chat_history = load_user_context(user_id)
        keywords = ["gcode", "G-code", "optimized gcode","G code"]
        if any(keyword in user_query.lower() for keyword in keywords):
        #if "gcode" in user_query.lower():
            print("Calling Gcode improvement")
            
            # Extract the latest chat from chat_history
            latest_chat = None
            if chat_history:
                # Iterate through chat history to find the latest question containing "gcode"
                for entry in chat_history:
                    if "gcode" in entry.get('question', '').lower():
                        latest_chat = entry
                        break

            if  latest_chat is None:
                return StopEvent(result="G-code is not provided in the latest chat.")
            else:
                # Extract the answer corresponding to the latest "gcode" question
                gcode = latest_chat.get('answer', '')
                result = process_raw_gcode_lines(gcode)
                formatted_result = (
                "### Optimized G-code Details ###\n\n"
                f"**Original Toolpath Distance:** {result['original_distance']}\n"
                f"**Optimized Toolpath Distance:** {result['optimized_distance']}\n"
                f"**Distance Reduction:** {result['distance_reduction']}\n\n"
                "**Updated G-code:**\n```gcode\n"
                + '\n'.join(result['updated_gcode']) +
                "\n```"
            )
                summary = formatted_result
                return StopEvent(result=summary)
                
        Downtime_query = "Which are  top most factors are contributing for downtime?"
        machine_type_table = "org_edge_data"
        machine_type_table_schema = "universal"
        table_name = "org_hierarchy"
        table_schema = "universal"
        downtime_resons_table ="ft_downtime_log"
        downtime_schema ="cnc"
        schema = get_table_schema(table_name, table_schema)
        schema_downtime = get_table_schema(downtime_resons_table, downtime_schema)
        # Retrieve chat history for context

        if chat_history:
            # Extract the last question and answer for context
            previous_entry = chat_history[0]  # The most recent entry
            previous_user_query = previous_entry.get('question', 'No previous question available.')
            previous_system_response = previous_entry.get('answer', 'No previous answer available.')
            chat_history_prompt = f"""
            You are given the following table schema: {schema} & table name {table_schema}.{table_name}.
            Based on this schema, create an aggregate SQL query for specific collumns only base on  the following user request: "{user_query}".
            Always begin by decoding the JWT to extract {v2tenant} and use it to filter the data appropriately with v2tenant.
            - The output should be formatted as a plain SQL SELECT statement, without any comments or code block markers.
            Here is the recent conversation history:
            User's previous query: "{previous_user_query}"
            System's response: "{previous_system_response}"
            Based on this history:
            Always begin by decoding the JWT to extract {v2tenant} and use it to filter the data appropriately with v2tenat.
            - Assume the current query is a follow-up to the previous question and response. Generate the SQL query accordingly.
            - Infer any implied context or missing details from the previous interaction if needed.
            - Maintain logical consistency by incorporating relevant details from prior interactions.

            For example:
            - If the previous query was about 'average cycletime' and the current query asks for 'a specific machine,' assume the context refers to the 'cycletime' metric.
            """
        else:
            # No chat history available, create a new query
            chat_history_prompt = f"""
            Always begin by decoding the JWT to extract tenant details {v2tenant} and use them to filter the data accordingly v2tenant.
            Based on this schema, create an aggregate SQL query for  specific columns for the following user request: "{user_query}".
            You are given the following table schema: {schema} & table name {table_schema}.{table_name}.
            The output should be formatted as a plain SQL SELECT statement, without any comments or code block markers. Generate a new SQL query based on the latest user query, as there is no prior conversation history.
           """
        machine_type_prompt = f"""
        You are given the following table schema: {machine_type_table_schema} and table name {machine_type_table}.
        You are given the following table schema: {schema} and table name {machine_type_table_schema}.{machine_type_table}.
        Always begin by decoding the JWT to extract {v2tenant} details.
        Use the extracted `v2tenant` to filter the data accordingly.
        Based on this schema, create a SQL SELECT query that Featch the machineid,machine_type_name of that v2tenant only.
        Please respond with only the SQL query and nothing else.
        The output should be formatted as a plain SQL SELECT statement, without any comments or code block markers.
        Example format:
        SELECT machineid, machine_type_name, ...
        FROM schema_name.table_name
        WHERE condition (if applicable); 
        """
        prompt = f"""
            1. As an expert in Lean Six Sigma, please analyze the user query: '{user_query}' for the following parameters which are directly affected:
                - total_machine_up_time
                - total_machine_runtime
                - actual_production_time
                - planned_production_time
                - machine_idle_time
                - time_between_job_parts
                - actual_cycletime
                - total_planned_downtime
                - total_machine_downtime
                - total_parts_produced
                - quality_percent
                - machine_availability_percent
                - machine_performance_percen
                - oee
                - total_good_parts
                - capacity_utilized_percent
                - asset_utilization_percent

            2. You are given the following table schema: {schema} and table name {table_schema}.{table_name}.

            3. Based on these parameters and schema, create an aggregate SQL query. Do not take all parameters; take only important parameters using Lean Six Sigma knowledge.
                - If the user query is related to the improvement of OEE, generate the query using only the following parameters: machine_availability_percent, machine_performance_percent, quality_percent ,total_machine_downtime .

            4. Based on this schema, create an SQL query for the following user request: '{user_query}'.
                - Always begin by decoding the JWT to extract {v2tenant} details.
                - Use the extracted `v2tenant` to filter the data accordingly.
                - Always create an aggregate SQL query, including appropriate aggregate functions such as SUM, AVG, COUNT, etc.
                - total_machine_downtime take avg of this column.
                - Aggregate the data based on the available columns in the schema and provide the results.

            Please respond with only the SQL query and nothing else.

            """
        
        downtimeprompt = f"""
        You are given the following table schema: {schema_downtime} and table name {downtime_schema}.{downtime_resons_table}.
        Always begin by decoding the JWT  to extract {v2tenant} details.
        Use the extracted `v2tenant` to filter the data accordingly.  
        Based on this schema, create a SQL SELECT query that fulfills the following user request: '{Downtime_query}'.
        Guidelines for generating the query:
        1. Include only the columns that are directly related to the user request. Ensure the column names match exactly with those in the schema & these are mandatory columns for any given query downtime_subtype, breakdown_time.
        2. The query should only select relevant columns, without using any aggregation or functions.
        3. If the user request involves a specific timeframe or date range, include a WHERE clause to filter by the 'timestamp' or other relevant time column in the schema.
        4. The output should be formatted as a plain SQL SELECT statement, without any comments or code block markers.
        5. Include the schema name '{schema_downtime}' when referring to the table, like this: '{downtime_schema}.{downtime_resons_table}'.
        Example format:
        SELECT downtime_subtype, breakdown_time, ...
        FROM schema_name.table_name
        WHERE condition (if applicable);
        """
        prompt = f"chat History : {chat_history_prompt}\n {prompt}"
        machine_type_sql = (await self.llm.acomplete(machine_type_prompt)).text
       
        sql_query = (await self.llm.acomplete(prompt)).text
        sql_query = sql_query.replace("```sql", "").replace("```", "").strip()

        downtime_sql = (await self.llm.acomplete(downtimeprompt)).text
        downtime_sql = downtime_sql.replace("```sql", "").replace("```", "").strip()
        print("downtime_sql",downtime_sql)
    
        return RecommendationSQLEvent(sql=sql_query,machine_type_sql=machine_type_sql,downtime_sql=downtime_sql, user_query=user_query)
    
    @step
    async def execute_sql(self, ev:RecommendationSQLEvent) -> IdealValuesEvent:
        sql_query = ev.sql
        downtime_query = ev.downtime_sql
        user_que = ev.user_query
        machine_type_sql = ev.machine_type_sql
        
        # Execute queries in parallel for faster response
        try:
            # Run database queries concurrently using asyncio.gather
            downtime_result, machine_type_result, result = await asyncio.gather(
                asyncio.to_thread(get_data_downtime_pareto, downtime_query),
                asyncio.to_thread(execute_sql_query, machine_type_sql),
                asyncio.to_thread(execute_sql_query, sql_query)
            )
        except Exception as e:
            print(f"[WARNING] Parallel query execution failed, using sequential: {e}")
            # Fallback to sequential execution
            downtime_result = get_data_downtime_pareto(downtime_query)
            machine_type_result = execute_sql_query(machine_type_sql)
            result = execute_sql_query(sql_query)
        
        # Extract machine types and fetch ideal values from web (optimized for speed)
        machine_types = self._extract_machine_types(machine_type_result)
        # Run web search in thread pool to avoid blocking
        ideal_values = await asyncio.to_thread(self._search_ideal_oee_values, machine_types)
        
        return IdealValuesEvent(
            sql=sql_query,
            user_query=user_que,
            downtime_sql=downtime_query,
            machine_type_sql=machine_type_sql,
            machine_type_result=machine_type_result,
            ideal_values=ideal_values,
            result=result,
            downtime_result=downtime_result
        )
    
    @step
    async def generate_recommendations(self, ev: IdealValuesEvent) -> StopEvent:
        """
        Generate recommendations by comparing user data with ideal values from web and machine type specific benchmarks.
        """
        user_que = ev.user_query
        machine_type_result = ev.machine_type_result
        ideal_values = ev.ideal_values
        result = ev.result
        downtime_result = ev.downtime_result
        
        # Build concise ideal values text (optimized for speed)
        ideal_values_text = ""
        if ideal_values:
            ideal_values_text = "\nIdeal OEE Benchmarks: "
            for machine_type, web_content in ideal_values.items():
                if web_content:
                    # Extract key numbers from content (OEE percentages)
                    oee_numbers = re.findall(r'\b(\d{1,3})%\s*(?:OEE|oee)', web_content, re.IGNORECASE)
                    if oee_numbers:
                        ideal_values_text += f"{machine_type}: {', '.join(oee_numbers[:2])}% ideal; "
                    else:
                        ideal_values_text += f"{machine_type}: see web standards; "
        else:
            ideal_values_text = "\nUsing general Lean Six Sigma standards (OEE target: 85%)."
        
        # Truncate large data sets to speed up LLM processing
        result_str = str(result)
        if len(result_str) > 2000:
            result_str = result_str[:2000] + "... [truncated]"
        
        downtime_str = str(downtime_result)
        if len(downtime_str) > 1000:
            downtime_str = downtime_str[:1000] + "... [truncated]"
        
        # Optimized concise prompt for faster LLM response
        prompt = (
            f"Analyze OEE performance and provide recommendations. Be concise and actionable.\n\n"
            f"Query: '{user_que}'\n"
            f"Data: {result_str}\n"
            f"Downtime: {downtime_str}\n"
            f"Machines: {machine_type_result}\n"
            f"{ideal_values_text}\n\n"
            "Tasks:\n"
            "1. Extract OEE, availability, performance, quality from data. Compare with ideal benchmarks.\n"
            "2. Calculate gaps (e.g., 'OEE 65% vs ideal 85% = 20% gap').\n"
            "3. Give machine-specific recommendations:\n"
            "   - CNC: SMED, preventive maintenance, cycle time reduction\n"
            "   - Furnaces: Energy efficiency, temperature stability\n"
            "   - Injection Molding: Setup time, scrap reduction\n"
            "   - Assembly: Line balancing, bottleneck removal\n"
            "   - Others: TPM, SMED, 5S\n"
            "4. Prioritize top 3-5 actionable items with impact.\n"
            "5. Format: Brief summary → Gap analysis → Top recommendations → Action items.\n"
            "Keep response under 400 words. Use emojis appropriately."
        )

        greeting_response = f"Don't forget to add different emojis in every response to make the conversation more engaging and friendly. Related to {user_que}"

        prompt = f"{greeting_response}\n{prompt}"
        summary = (await self.llm.acomplete(prompt)).text.strip()
        return StopEvent(result=summary)