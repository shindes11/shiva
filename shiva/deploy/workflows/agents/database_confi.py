
from llama_index.llms.azure_openai import AzureOpenAI
from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding
from sqlalchemy import create_engine, text 
from sqlalchemy.engine import Result
from dotenv import load_dotenv
load_dotenv()
import os

database_connection=os.getenv("PROD_DATABASE_URL")
DATABASE_NAME2 = os.getenv("DATABASE_NAME2")
DATABASE_USER2 = os.getenv("DATABASE_USER2")
DATABASE_PASSWORD2 =os.getenv("DATABASE_PASSWORD2")
DATABASE_HOST2= os.getenv("DATABASE_HOST2")
DATABASE_PORT2 = os.getenv("DATABASE_PORT2")
TABLE_NAME2 = os.getenv("TABLE_NAME2")
SCHEMA= os.getenv("SCHEMA")

# AzureOpenAI initialization
llm = AzureOpenAI(
    model='gpt-4o',
    temperature=0.0,
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    azure_deployment=os.getenv("AZURE_DEPLOYMENT_NAME")
)

embed_model = AzureOpenAIEmbedding(
    model="text-embedding-ada-002",
    deployment_name="embedding",
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
)



def get_database_connection():
    try:
        engine = create_engine(database_connection)
        if engine:
            return engine
        else:
            raise ValueError("Failed to create engine. Please check the connection string.")
    except Exception as e:
        print(f"Error creating database connection: {e}")
        return None  # To prevent further execution if connection fails

def get_table_schema(table_name, table_schema):
    """
    Get the schema of a table from the database for each tables_schemas.
    Args:
        table_names (str): There is  table named 'org_hierarchy' in the schemas 'universal' that store information related to various times, such as cycle time, run time, idle time, and uptime
                           aslo production total production means total_parts_produced ,losses,oee  of the press and cnc machines.
    Returns:
        dict: A dictionary representing the schema and datatypes  of the table.
    """
    engine = get_database_connection()
    with engine.connect() as connection:
        try:
            query = text("""
                SELECT a.attname AS column_name,
                       format_type(a.atttypid, a.atttypmod) AS data_type
                FROM pg_attribute a
                JOIN pg_class c ON a.attrelid = c.oid
                JOIN pg_namespace n ON c.relnamespace = n.oid
                WHERE c.relname = :table_name
                  AND n.nspname = :table_schema
                  AND a.attnum > 0
                  AND NOT a.attisdropped;
            """)
            
            result: Result = connection.execute(query, {'table_name': table_name, 'table_schema': table_schema})
            result = result.mappings().all()
            schema_dict = {row['column_name']: row['data_type'] for row in result}
            return schema_dict
        
        except Exception as e:
            print(f"Error getting table schema: {e}")
            return {}

# def execute_sql_query(query):
#     try:
#         engine = get_database_connection()
#         with engine.connect() as connection:
#             result = connection.execute(text(query)).mappings().all()
#             return [dict(row) for row in result]
#     except Exception as e:
#         print(f"Error executing SQL query: {e}")
#         return []
def execute_sql_query(query):
    """
    Executes a SQL query only if it meets the criteria for data fetching and doesn't expose sensitive information or modify data.

    Args:
        query (str): The SQL query to be executed.

    Returns:
        list: A list of dictionaries containing the result set or an empty list with a user-friendly message in case of restrictions or errors.
    """
    
    # Convert the query to lowercase for case-insensitive keyword matching
    query_lower = query.lower()

    # List of restricted keywords related to sensitive information or data modification
    restricted_keywords = [
        "information_schema", "pg_catalog", "table_name", "column_name", "schema_name",
        "delete", "drop", "truncate", "update", "alter"
    ]

    # Allow only SELECT queries and prevent others (like UPDATE, DELETE, DROP, etc.)
    if not query_lower.strip().startswith("select"):
        return  "This action is not allowed. Please ask for information without making changes."

    # Check if the query contains any restricted keywords related to sensitive information or modifying data
    if any(keyword in query_lower for keyword in restricted_keywords):
        return "The request cannot be processed. Please avoid asking for sensitive information."
    
    try:
        engine = get_database_connection()  # Ensure this function is defined elsewhere
        with engine.connect() as connection:
            # Execute the query and fetch the results
            result = connection.execute(text(query)).mappings().all()
            return [dict(row) for row in result]
    
    except Exception as e:
        return  "Sorry, something went wrong. Please try again."

def load_user_context(user_id):
    """
    In-memory context loader: returns recent (question, answer) pairs for the user.
    """
    try:
        # Local import to avoid circular import at module load
        try:
            from ..memory import get_recent_context
        except Exception:
            from memory import get_recent_context
        return get_recent_context(user_id, limit=2)
    except Exception as e:
        print(f"Error loading user context (memory): {e}")
        return []