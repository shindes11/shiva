from sqlalchemy import create_engine, text 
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
from tools.functions import decodeJwt 
import json
from PR_gcode import PR_code
def extract_blocktext(blocks):
    return '\n'.join(block['blocktext'] for block in blocks)

def format_gcode(gcode: str) -> str:
    lines = gcode.splitlines()
    formatted_lines = [] 
    for line in lines:
        line = line.strip()  # Remove extra spaces
        if line.startswith("("):  # Comments
            formatted_lines.append(f"    {line}")
        elif line.startswith("N"):  # Line numbers
            formatted_lines.append(f"\n{line}")
        elif line.startswith("T"):  # Tool changes
            formatted_lines.append(f"\n  {line}")
        else:  # Regular G-code
            formatted_lines.append(f"   {line}")
    return "\n".join(formatted_lines)

class SQLEvent(Event):
    sql: str
    user_query: str
class JwtDecode(Event):
    tenant_id: Optional[str]
    user_query: str 
    user_id: Optional[str]
    role: Optional[str]
class GcodeGeneratorFlow(Workflow):
    def __init__(self, llm, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.llm = llm

    @step
    async def getTenant(self, ev :StartEvent) -> StopEvent | JwtDecode:
        user_query = ev.query
        extracted_text = ""
        keywords = ["image", "url", "images","generate gcode"]
        if any(keyword in user_query.lower() for keyword in keywords):
            url_keyword = "url:"
            extracted_url = None
            if url_keyword in user_query:
                url_start = user_query.find(url_keyword) + len(url_keyword)
                url_end = user_query.find(" ", url_start)  # Assuming URLs are space-separated
                if url_end == -1:  # If no space is found, take the rest of the string
                    url_end = len(user_query)
                extracted_url = user_query[url_start:url_end].strip()
                print(f"Extracted URL: {extracted_url}")
            if extracted_url is not None:
                print(" Calling function Images to Gcode Generator ")
                #extracted_text = extract_text_from_image_url(extracted_url)
            else:
                extracted_text = """a Jf MB 2x5
                                KA»
                                =0,5*XX . . xee
                                ae Po
                                3g ta 3 sg
                                oe 3 8 | _¢g SH 3
                                ®) 33] 644 4 3 Br Ss
                                S| @ a i z a 8
                                L | —
                                LT a
                                a
                                2840.03 38+0.02
                
                """
            prompt = f"""
             f"Don't take more time withhin a few seconds give the response beacouse if it take more time then it will give timeout error."
                You are an expert in CNC machining, G-code programming, and engineering drawing interpretation for a 3-axis CNC machine.
            Your task is to analyze the provided engineering drawing image, extract relevant data, and generate an accurate and efficient G-code program.

            User Inputs:

            Spindle Speed: 1500 RPM

            Feed Rate: 100 mm/min

            Process:

            Based on the extracted data{extracted_text} apply suitable G-codes for operations like Facing, Roughing, Finishing, Threading (if applicable), and Parting.
            Perform tool changes using T followed by M06.
            Manage coolant with M08 (ON) during cutting and M09 (OFF) after machining.
            Apply spindle speed (spindle_speed) and feed rate (feed_rate) defualt values.
            For threading (e.g., M30x2-6g), use G76 or G92 as needed.
            Validation and Optimization
            Ensure generated G-code is accurate and safe for the machine.
            Provide clear comments in the G-code for understanding.
            
            Generate the G-code using only the extracted information. Avoid assumptions beyond the visible data. If additional details are required, indicate missing information clearly. Output a complete G-code program for machining the specified part.

            """
            response = (await self.llm.acomplete(prompt)).text
            return StopEvent(result = response)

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
    async def generate_sql(self, ev: JwtDecode) -> SQLEvent| StopEvent:
        user_query = ev.user_query
        keywords = ["pr56", "pr 56"]
        if any(keyword in user_query.lower() for keyword in keywords):
            print("Calling PR 56")
            Gcode = f"```gcode\n{PR_code}\n```"
            return StopEvent(result=Gcode)
        v2tenant = ev.tenant_id
        user_id = ev.user_id
        role = ev.role
        table_name ="ft_gcode_optimized"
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

        You are given the following table schema: {schema} & table name {table_schema}.{table_name}.
        Based on this schema, create an SQL query for the following user request: {user_query}.
        Always begin by decoding the JWT to extract {v2tenant} details.
        Use the extracted `v2tenant` to filter the data accordingly.
        The output should be formatted as a plain SQL SELECT statement, without any comments or code block markers.
        1. Generate an SQL query based on {user_query}.
        2. Use the extracted `v2tenant` to filter the data accordingly.
        3. Fetch the latest date data from the table. If the user asks for optimized gcode, then find the `part_id` using a `LIKE` clause based on the part provided in {user_query}, and select the optimized gcode along with `toolpath_saved` and `cycletime_saved` values for that `part_id`.
        4. If user not specify the part_id then take the latest part_id from the chat_history and select the optimized gcode along with `toolpath_saved` and `cycletime_saved` values for that `part_id`.
        Example:
        SELECT optimized_gcode, part_id, toolpath_saved, cycletime_saved 
        FROM ft_gcode_optimized 
        WHERE part_id LIKE '%<part_id_from_user_query>%'
    when ask for only gcode then only return the gcode raw gcode without any explanation or anything else.
        SELECT raw_gcode, part_id
        FROM ft_gcode_optimized 
        WHERE part_id LIKE '%<part_id_from_user_query>%'
    When user ask about gcode comparison then provide the gcode with any explanation.
        SELECT part_id ,comparison
        FROM ft_gcode_optimized 
        WHERE part_id LIKE '%<part_id_from_user_query>%'

        """
        prompt = f"chat History : {chat_history_prompt}\n {prompt}"
        sql_query = (await self.llm.acomplete(prompt)).text
        print("------")
        print(sql_query)
        print("------")
        sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
        
        return SQLEvent(sql=sql_query, user_query=user_query) 
    @step
    async def execute_sql(self, ev: SQLEvent) -> StopEvent:
        sql_query = ev.sql
        user_que = ev.user_query
        result_list = execute_sql_query(sql_query)  # Assuming this returns a list

        if not result_list or not isinstance(result_list, list):
            response_message = (
                "We are currently working on the optimized G-code for this part. "
                "If you have any other questions, feel free to ask!"
            )
            return StopEvent(result=response_message)

        result = result_list[0]

        if "optimized_gcode" in result:  # Optimized query case
            formatted_result = (
                "### Optimized G-code Details ###\n\n"
                f"**Optimized Toolpath saved:** {result.get('toolpath_saved', 'N/A')}\n"
                f"**Cycletime saved:** {result.get('cycletime_saved', 'N/A')}\n\n"
                "**Optimized G-code:**\n```gcode\n"
                + result["optimized_gcode"] +
                "\n```"
            )

        elif "raw_gcode" in result:  # Raw G-code case
            formatted_result = (
                "### Raw G-code ###\n\n```gcode\n"
                + result["raw_gcode"] +
                "\n```"
            )

        elif "comparison" in result:  # G-code comparison case
            # Expecting comparison as a string like "optimized_line | original_line"
            comparison_lines = result["comparison"].splitlines()

            # Format into aligned columns
            table_header = (
                "Optimized G-code".ljust(60) + " | " + "Original G-code (Line #)"
            )
            separator = "=" * len(table_header)
            formatted_lines = [table_header, separator]

            for line in comparison_lines:
                parts = line.split("|")
                if len(parts) == 2:
                    optimized, original = parts
                    formatted_lines.append(optimized.strip().ljust(60) + " | " + original.strip())
                else:
                    formatted_lines.append(line)
            formatted_result = "\n".join(formatted_lines)

        else:
            formatted_result = "No valid G-code found for this part."

        return StopEvent(result=formatted_result)
