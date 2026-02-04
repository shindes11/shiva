import asyncio
from llama_index.core.workflow import (
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)
from typing import Optional
from llama_index.llms.azure_openai import AzureOpenAI
from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding
from sqlalchemy import create_engine, text 
from sqlalchemy.engine import Result
from dotenv import load_dotenv
load_dotenv()
import os

from .database_confi import llm, get_database_connection , get_table_schema, execute_sql_query,load_user_context
from tools.functions import decodeJwt , analyzeGraph

# AzureOpenAI initialization
class JwtDecode(Event):
    tenant_id: Optional[str]
    user_query: str 
    user_id: Optional[str]
    role: Optional[str]
    
class GraphGeneratorEvent(Event):
    sql: str
    user_query: str
class GraphGeneratorFlow(Workflow):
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
    async def generate_sql(self, ev: JwtDecode) -> GraphGeneratorEvent:
        user_query = ev.user_query
        v2tenant = ev.tenant_id
        user_id = ev.user_id
        if "downtime " in user_query.lower():
            print("entering into Downtime")
            table_name = "dm_breakdown_by_reason_daily"
            table_schema = "cnc"
            schema = get_table_schema(table_name, table_schema)
            # Retrieve chat history for context
            chat_history = load_user_context(user_id)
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
            You are given the following table schema: {schema} and table name {table_schema}.{table_name}.
            Always begin by decoding the JWT  to extract {v2tenant} details.
            Use the extracted `v2tenant` to filter the data accordingly.  
            Based on this schema, create a SQL SELECT query that fulfills the following user request: '{user_query}'.
            Guidelines for generating the query:
            1. Include only the columns that are directly related to the user request. Ensure the column names match exactly with those in the schema & these are mandatory columns for any given query downtime_subtype, breakdown_time.
            2. The query should only select relevant columns, without using any aggregation or functions.
            3. If the user request involves a specific timeframe or date range, include a WHERE clause to filter by the 'timestamp' or other relevant time column in the schema.
            4. The output should be formatted as a plain SQL SELECT statement, without any comments or code block markers.
            5. Include the schema name '{table_schema}' when referring to the table, like this: '{table_schema}.{table_name}'.
            Example format:
            SELECT downtime_subtype, breakdown_time, ...
            FROM schema_name.table_name
            WHERE condition (if applicable);
            """
            prompt = f"prompt:{prompt}"
            sql_query = (await self.llm.acomplete(prompt)).text
            sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
            print("sql_query",sql_query)
            return GraphGeneratorEvent(sql=sql_query, user_query=user_query) 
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
        You are given the following table schema: {schema} & table name {table_schema}.{table_name}.
        Based on this schema, create an SQL query for the following user request: {user_query}.
        Always begin by decoding the JWT to extract {v2tenant} details.
        Use the extracted `v2tenant` to filter the data accordingly.
        For all other types of queries, create the SQL query based on the schema without including the predefined production columns.

        If the user asks for daily data, provide hourly data by extracting the hour from the `timestamp` column (which is in epoch milliseconds).
        If the user asks for monthly, weekly provide every  date-wise aggregated data  and for year take the monthwise aggregation of the data.
        If the user ask about cycletime realated then take the average of actual_cycletime .less cycletime is good for the machine.
        production deviation means total_part produced for each machine .dont take throuhput_devaition for this also dont take the defferce between total_part_produced and target_part.
        Please respond with only the SQL query and nothing else.
        """
        
        prompt = f"chat History : {chat_history_prompt}\n {prompt}"
        sql_query = (await self.llm.acomplete(prompt)).text
        sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
        print("sql_query",sql_query)
        return GraphGeneratorEvent(sql=sql_query, user_query=user_query)

    @step
    async def execute_sql(self, ev: GraphGeneratorEvent) -> StopEvent:
        sql_query = ev.sql
        user_que = ev.user_query
        result = execute_sql_query(sql_query)
       
        # Determine the chart type based on the user query
        chart_type = None
        if "bar " in user_que.lower():
            chart_type = "bar"
        elif "pie" in user_que.lower():
            chart_type = "pie"
        elif "line" in user_que.lower():
            chart_type = "line "
        elif "scatter " in user_que.lower():
            chart_type = "scatter"
        elif "histogram" in user_que.lower():
            chart_type = "histogram"
        elif "area chart" in user_que.lower():
            chart_type = "area chart"
        elif "bubble chart" in user_que.lower():
            chart_type = "bubble chart"
        elif "heatmap" in user_que.lower():
            chart_type = "heatmap"
        elif "box plot" in user_que.lower():
            chart_type = "box plot"
        elif "violin plot" in user_que.lower():
            chart_type = "violin plot"
        
        # Prepare the prompt dynamically based on the chart type
        #response = get_chartjs_config_auto(result,chart_type=chart_type)
        prompt = f"""
        For foramting dont take more time withhin a few seconds give the response beacouse if you take more time then it will give timeout error.
        In the result if there is time related values then it is in miliseconds alwayes remeber this.
        The user has requested a {chart_type}. Based on the SQL query result, format the data required for a {chart_type} and provide an explanation of the chart.
        SQL Query: {sql_query}
        Query Result: {result}
        Generate the data required for the {chart_type}  is always in JSON formate.
        The user has not  specified a chat type .analyze the data and provide the best chart type for the given data.
        Instructions:
                    - Analyze the query result to dynamically generate the labels, data, background colors, and graph size.
                    - Dynamically determine the width and height of the graph based on the query result.
                    - Ensure the response is in valid JSON format.
                    - Add colors dynamically based on the data values.
                    - Do not include any hardcoded values; all values should be derived from the query result.
                    - Provide only the JSON output in valid JSON format without any additional explanations or text.
                    Response should be json that is in code formate.
                    - The JSON should include the chart type, data, and options for the chart.
                    Example:
                    The user has requested a {chart_type}. Based on the SQL query result, generate the JSON data required for the {chart_type} chart as follows:

                    {{
                      "chartType": "{chart_type}",
                      "data": {{
                        "labels": [<dynamic_labels_based_on_result>],
                        "datasets": [{{
                          "data": [<dynamic_data_based_on_result>],
                          "backgroundColor": [<dynamic_colors_based_on_result>]
                        }}]
                      }},
                      "options": {{
                       "scales": {{
                            "xAxes": [{{
                                "type": "category",
                                "scaleLabel": {{
                                "display": true,
                                "labelString": <dynamic_x_axis_label_based_on_result>
                                }}
                            }}],
                            "yAxes": [{{
                                "scaleLabel": {{
                                "display": true,
                                "labelString": <dynamic_y_axis_label_based_on_result>
                                }}
                            }}],
                        "title": {{
                          "display": true,
                          "text": <dynamic_chart_title_based_on_result>
                        }}
                      }}
                    }}
                    }}
                    
            """
        #prompt = f"give the formate required for {chart_type}using {user_que} and also give the explanation of the chart.from {response}"
        prompt = f"prompt:{prompt}"
        #Call the LLM to process the prompt
        response = await self.llm.acomplete(prompt)
        return StopEvent(result=response)
