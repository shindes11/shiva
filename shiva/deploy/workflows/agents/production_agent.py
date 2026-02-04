from llama_index.core.workflow import Event, StartEvent, StopEvent, Workflow, step
from typing import Optional
from dotenv import load_dotenv

from .database_confi import (
    llm,
    get_database_connection,
    get_table_schema,
    execute_sql_query,
    load_user_context,
)
from tools.functions import decodeJwt

load_dotenv()
class JwtDecode(Event):
    tenant_id: Optional[str]
    user_query: str 
    user_id: Optional[str]
    role: Optional[str]
    

class SQLEvent(Event):
    sql: str
    user_query: str

class ProductionReportFlow(Workflow):
    def __init__(self, llm, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.llm = llm
   
    @step
    async def getTenant(self, ev :StartEvent) -> JwtDecode:
        user_query = ev.query or ""
        token_keyword = "token:"

        # Default: whole query is the natural-language question
        user_ques = user_query.strip()

        if token_keyword in user_query:
            # Extract everything before "token:" as user question
            user_ques = user_query.split(token_keyword, 1)[0].strip()

            # Robust token extraction between single quotes after "token:"
            token_start_idx = user_query.find(token_keyword) + len(token_keyword)
            first_quote = user_query.find("'", token_start_idx)
            second_quote = user_query.find("'", first_quote + 1) if first_quote != -1 else -1

            token = None
            if first_quote != -1 and second_quote != -1:
                token = user_query[first_quote + 1 : second_quote]

            decoded_token = decodeJwt(token) if token else {}
            tenant_id = decoded_token.get("V2tenant")
            user_id = decoded_token.get("user_id")
            role = decoded_token.get("role")

            return JwtDecode(
                user_query=user_ques,
                tenant_id=tenant_id,
                user_id=user_id,
                role=role,
            )

        # No token provided
        return JwtDecode(user_query=user_ques, tenant_id=None, user_id=None, role=None)
    @step
    async def generate_sql(self, ev: JwtDecode) -> SQLEvent:
        user_query = ev.user_query
        v2tenant = ev.tenant_id
        user_id = ev.user_id
        role = ev.role
        table_name = "org_hierarchy"
        table_schema = "universal"
        schema = get_table_schema(table_name, table_schema)
        # Retrieve chat history for context
        chat_history = load_user_context(user_id)

        if chat_history:
            # Extract the last question and answer for context
            previous_entry = chat_history[0]  # The most recent entry
            previous_user_query = previous_entry.get('question', 'No previous question available.')
            previous_system_response = previous_entry.get('answer', 'No previous answer available.')
            chat_history_prompt = f"""
            Conversation history:
            - Previous user query: "{previous_user_query}"
            - Previous system answer: "{previous_system_response}"

            Treat the current query as a follow-up and keep it logically consistent with the above.
            """
        else:
            # No chat history available, create a new query
            chat_history_prompt = f"""
            There is no previous conversation. Treat this as a fresh query.
            """

        base_sql_prompt = f"""
        You are an expert SQL generator.
        Use the schema: {table_schema}.{table_name} with definition: {schema}.

        User request: "{user_query}"
        Tenant filter value (v2tenant): "{v2tenant}"

        Rules:
        - Always filter data using the v2tenant value where appropriate.
        - Return a single plain SQL SELECT statement (no comments, no code blocks).
        - Do not add explanations, only SQL.

        For overall daily production status / reports (e.g. today, yesterday, or a specific date):
        - Return columns:
          - current_day_total_parts_produced: sum(total_parts_produced) for the requested day.
          - previous_day_total_parts_produced: sum(total_parts_produced) for exactly 1 calendar day before the requested day.
          - sum(actual_production_time) for the requested day.
          - avg(oee) for the requested day.
          - sum(downtime) for the requested day.
          - avg(capacity_utilization) for the requested day.
          - sum(total_machine_runtime) for the requested day.
          - avg(part_per_hour) for the requested day.
          - number_of_active_machines for the requested period.

        Make sure:
        - If the user asks for "today", previous_day_total_parts_produced is for yesterday.
        - If the user asks for "yesterday", previous_day_total_parts_produced is for the day before yesterday.

        For cycletime questions:
        - Return average cycletime (in milliseconds) and any groupings the user requests.

        For machine-specific questions:
        - Group results per machine.
        """
        shiftwise_production_query = f"""
        If the user specifically asks for shift-wise production:
        - Return columns:
          - current_shift_total_parts_produced: sum(total_parts_produced) for the requested shift and date.
          - previous_shift_total_parts_produced: sum(total_parts_produced) for the same shift exactly 1 day before.
          - sum(actual_production_time) for the requested shift.
          - avg(oee) for the requested shift.
          - sum(downtime) for the requested shift.
          - avg(capacity_utilization) for the requested shift.
          - sum(total_machine_runtime) for the requested shift.
          - avg(part_per_hour) for the requested shift.
        - Filter by:
          - v2tenant,
          - requested date or date range,
          - shift identifier in the user query.
        """

        full_prompt = (
            f"{chat_history_prompt}\n"
            f"{base_sql_prompt}\n"
            f"For shift-wise production, follow this additional guidance:\n"
            f"{shiftwise_production_query}\n"
            "Return only the final SQL query."
        )

        sql_query = (await self.llm.acomplete(full_prompt)).text
        sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
        print("sql_query",sql_query)
        return SQLEvent(sql=sql_query, user_query=user_query)

    @step
    async def execute_sql(self, ev: SQLEvent) -> StopEvent:
        sql_query = ev.sql
        user_que = ev.user_query

        # Execute SQL safely
        try:
            result = execute_sql_query(sql_query)
        except Exception as e:
            error_msg = f"Failed to execute SQL for query '{user_que}': {e}"
            return StopEvent(result=error_msg)

        production_template = f"""
            Here is a simple summary of the overall production:

            We made total_parts_produced parts in actual_production_time using count_of_machines machines. 
            This is compared with the previous day, when we made total_production parts (1 day before the day of this report).

            On average, the machines were running for total_machine_runtime, and produced about part_per_hour parts in one hour.
            The average performance of the machines (oee) was oee%, and the total time when machines were not running (downtime) was downtime.
            The machines used capacity_utilization% of the available capacity.

            If you want to know more about any particular machine or line, you can ask for that.

            instruction:
            - Write the summary in very simple, non-technical language so that anyone on the shop floor or in management can understand it easily.
            - Clearly say whether today’s production is more, less, or about the same as the previous day.
            - Mention the previous day’s total_production in the summary so the user can see the comparison.
            - Avoid technical words like “OEE” or “capacity utilization” without explaining them in simple terms.
            """

        shiftwise_production_template = f"""
        Here is a simple summary of the production for this shift:

        In this shift, we made total_parts_produced parts in actual_production_time.
        On the same shift yesterday, we made total_production parts, so you can see if this shift is doing better, worse, or about the same as yesterday.

        The machines in this shift were running for total_machine_runtime, and on average they made part_per_hour parts in one hour.
        The average performance of the machines was oee%, and the total time when machines were stopped (downtime) was downtime.

        If you want details for a particular machine in this shift, you can ask for it.

        instruction:
        - Write the summary in very simple, non-technical language, easy for any operator, supervisor, or manager to understand.
        - Clearly say whether this shift’s production is more, less, or about the same as the same shift yesterday.
        - Mention yesterday’s same-shift total_production value in the summary for comparison.
        - Avoid technical words like “OEE” or “capacity utilization” without explaining them in simple terms.
        """
        prompt = (
            "Please create a short, clear summary for the user based on the production data below.\n"
            f"User query: '{user_que}'.\n"
            f"Raw results: {result}.\n"
            "All time values are stored in milliseconds. When describing time:\n"
            "- Convert to seconds if >= 1,000 ms.\n"
            "- Convert to minutes if >= 60 seconds.\n"
            "- Convert to hours if >= 60 minutes.\n"
        )

        language_prompt = (
            f"Respond strictly in the same language as this user query: '{user_que}'. "
            "Do not translate to any other language."
        )

        greeting_response = (
            "Add a friendly tone to the answer. "
            f"If the user is asking for an overall production status or report, use this template as a guide: {production_template} "
        )

        prompt = (
            f"{greeting_response}\n"
            f"{prompt}\n"
            f"{language_prompt}\n"
            f"For shift-wise production reports, also follow this template: {shiftwise_production_template}"
        )

        summary = (await self.llm.acomplete(prompt)).text.strip()
        return StopEvent(result=summary)