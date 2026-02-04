import asyncio
from llama_index.core.workflow import (
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)
from typing import Optional
from .database_confi import llm, get_database_connection , get_table_schema, execute_sql_query,load_user_context
from tools.functions import decodeJwt, process_raw_gcode_lines
class JwtDecode(Event):
    tenant_id: Optional[str]
    user_query: str 
    user_id: Optional[str]
    role: Optional[str]

class cycletimeRecommendation(Event):
    sql: str
    cycletime_sql : str
    user_query: str
   
class cycletimeRecommendationFlow(Workflow):
    def __init__(self, llm, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.llm = llm
   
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
    async def generate_sql(self, ev: JwtDecode) -> StopEvent| cycletimeRecommendation:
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
          
        table_name = "dm_partwise"
        table_schema = "cnc"
        gcode_table = "ft_gcode_optimized"
        gcode_schema = "cnc"
        schema = get_table_schema(table_name, table_schema)
        optimized_gcode_schema = get_table_schema(gcode_table, gcode_schema)
       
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
        prompt = f"""
            1. As an expert in Lean Six Sigma, please analyze the user query: '{user_query}' for the following parameters which are directly affected:
                - partid
                - machineid
                - total_machine_runtime
                - machine_idle_time
                - avg_cycletime
                - total_parts_produced
                
            2. You are given the following table schema: {schema} and table name {table_schema}.{table_name}.

            3. Based on these parameters and schema, create an aggregate SQL query. Do not take all parameters; take only important parameters using Lean Six Sigma knowledge.
                - If the user query is related to the improvement of cycle time, generate the query using only the following parameters and for yestardays data only : actual_cycletime,total_machine_runtime,actual_prodcution_time ,machine_idle_time, time_between_job_parts,total_parts_produced of each.
            4. Based on this schema, create an SQL query for the following user request: '{user_query}'.
                - Always begin by decoding the JWT to extract {v2tenant} details.
                - Use the extracted `v2tenant` to filter the data accordingly.
                - Always create an aggregate SQL query, including appropriate aggregate functions such as SUM, AVG, COUNT, etc.
                - Aggregate the data based on the available columns in the schema and provide the results.

            Please respond with only the SQL query and nothing else.

            """
        cycletime_gcode_optimized_prompt = f"""
           You are given the following table schema: {optimized_gcode_schema} and table name {gcode_schema}.{gcode_table}.
            1. Based on this schema, create an SQL query for the following user request: '{user_query}'.
            2. You are given the following table schema: {optimized_gcode_schema} and table name {gcode_schema}.{gcode_table}.
            3. the output should be formatted as a plain SQL SELECT statement, without any comments or code block markers.
            4. Always begin by decoding the JWT to extract {v2tenant} details.
            5. Use the extracted `v2tenant` to filter the data accordingly.
            6. based on this take cycletime_saved columns take the this is in miliseconds take the avg of  one day from latest data in the table for dictinct part_id aslo dont consider duplicates data.
            7. Always create an aggregate SQL query, including appropriate aggregate functions such as SUM, AVG, COUNT, etc.
            8. Aggregate the data based on the available columns in the schema and provide the results.

            9. Please respond with only the SQL query and nothing else.
            Example format:
                SELECT  DISTINCT part_id ,column1, column2, ...
                FROM {gcode_schema}.{gcode_table}
                WHERE condition (if applicable);

        """
        
        
        prompt = f"chat History : {chat_history_prompt}\n {prompt}"
        sql_query = (await self.llm.acomplete(prompt)).text
        sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
        print("--------")
        print(sql_query)
        print("--------")
        cycletime_prompt = f"{cycletime_gcode_optimized_prompt}"
        cycletime_sql_query = (await self.llm.acomplete(cycletime_prompt)).text

        cycletime_sql_query = cycletime_sql_query.replace("```sql", "").replace("```", "").strip()
        print("--------")
        print(cycletime_sql_query)
        print("--------")
        return cycletimeRecommendation(sql=sql_query,cycletime_sql=cycletime_sql_query, user_query=user_query)
    
    @step
    async def execute_sql(self, ev:cycletimeRecommendation) ->StopEvent :
        sql_query = ev.sql
        
        user_que = ev.user_query
        result = execute_sql_query(sql_query) 
        print("--------")
        print(result)
        print("--------")
        cycletime_gcode_optimized_sql = ev.cycletime_sql
        
        cycletime_result = execute_sql_query(cycletime_gcode_optimized_sql)
        
        cycletime_prompt = f"""
            Give the step that used to reduced cycletime 
            You are a factory floor expert who helps reduce the time it takes to make each part (cycle time).  
            Your job is to give very simple advice that any machine operator can understand, even if they don’t know technical words.
            You have the following machine data from yesterday: {result}
                1. As an expert in Lean Six Sigma,5S please analyze the user query: '{user_que}' and {result}.
                2. Based on Lean Six Sigma principles, compare the provided values with ideal Lean Six Sigma standards and provide the best practices and improvement steps for the user.
            Give the user recommendations on how to improve the cycle time for the part by using optimized gcode.
                1. By using this optimized G-code, we can save approximately {cycletime_result} daily for each part. 
            Using only this data, give clear and simple tips to help operators make parts faster. 
            Focus on where time is being lost and how to fix it in easy steps. 
            Don’t use any technical terms or complex ideas. 
            Make your suggestions short, direct, and easy to follow.

            Lastly Give recommdation that which part should assign to which machine and which shift so that it will produced more part with less cycletime.
            Also tell that if you want optimzed gcode for partcular part then aslo i will give you optimized gcode for that part.
            "All time data in the table is stored in milliseconds. When handling time values, convert them as follows:\n"
            "- If the value is 1,000 milliseconds or more, convert it into seconds.\n"
            "- If it is 60 seconds or more, convert it into minutes.\n"
            "- If it is 60 minutes or more, convert it into hours."
            """

        greeting_response =f"Don't forgot to  add different different  emojis in every response to make the conversation more engaging and friendly.Related {user_que}"
        prompt = f"{greeting_response}\n {cycletime_prompt} "
        summary = (await self.llm.acomplete(prompt)).text.strip()
        return StopEvent(result=summary)