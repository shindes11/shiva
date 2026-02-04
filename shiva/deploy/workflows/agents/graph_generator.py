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
            table_name = "ft_downtime_log"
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
       
        # Enhanced chart type detection with comprehensive pattern matching
        user_query_lower = user_que.lower()
        chart_type = None
        
        # Comprehensive chart type detection - check in order of specificity
        chart_patterns = {
            "bubble chart": ["bubble chart", "bubble plot", "bubble"],
            "area chart": ["area chart", "area plot", "area"],
            "box plot": ["box plot", "boxplot", "box and whisker"],
            "violin plot": ["violin plot", "violin"],
            "heatmap": ["heatmap", "heat map", "correlation matrix"],
            "histogram": ["histogram", "frequency chart"],
            "scatter": ["scatter", "scatter plot", "scatter chart"],
            "pie": ["pie chart", "pie"],
            "bar": ["bar chart", "bar graph", "bar", "column chart", "column"],
            "line": ["line chart", "line graph", "line"],
            "radar": ["radar chart", "radar", "spider chart"],
            "doughnut": ["doughnut chart", "donut chart", "doughnut"],
            "polar": ["polar chart", "polar area"],
            "combo": ["combo chart", "combined chart"],
            "treemap": ["treemap", "tree map"],
            "gauge": ["gauge chart", "gauge", "speedometer"],
            "funnel": ["funnel chart", "funnel"],
            "waterfall": ["waterfall chart", "waterfall"],
            "candlestick": ["candlestick", "ohlc"],
            "stock": ["stock chart", "stock"],
        }
        
        # Check for chart type in user query
        for detected_type, patterns in chart_patterns.items():
            for pattern in patterns:
                if pattern in user_query_lower:
                    chart_type = detected_type
                    break
            if chart_type:
                break
        
        # Chart-type-specific JSON structure templates
        chart_type_requirements = {
            "pie": {
                "description": "PIE/DOUGHNUT Chart - Single dataset with array of numeric values",
                    "json_structure": {
                        "chartType": "pie",
                        "data": {
                            "labels": ["<categorical_labels_from_result>"],
                            "datasets": [{
                                "data": ["<numeric_values_array>"],
                                "backgroundColor": ["<color_for_each_value>"],
                                "borderColor": "<border_color>",
                                "borderWidth": 1
                            }]
                        },
                        "options": {
                            "responsive": True,
                            "plugins": {
                                "title": {"display": True, "text": "<chart_title>"},
                                "legend": {"display": True, "position": "right"}
                            }
                        }
                    },
                "rules": "Labels and data arrays must have same length. backgroundColor must be array matching data length."
            },
            "doughnut": {
                "description": "DOUGHNUT Chart - Same as pie but with type 'doughnut'",
                "json_structure": {
                    "chartType": "doughnut",
                    "data": {
                        "labels": ["<categorical_labels>"],
                        "datasets": [{
                            "data": ["<numeric_values>"],
                            "backgroundColor": ["<colors_array>"]
                        }]
                    },
                    "options": {"responsive": True, "plugins": {"title": {"display": True}}}
                }
            },
            "bar": {
                "description": "BAR Chart - Multiple datasets supported, categorical x-axis",
                "json_structure": {
                    "chartType": "bar",
                    "data": {
                        "labels": ["<x_axis_labels>"],
                        "datasets": [{
                            "label": "<series_name>",
                            "data": ["<numeric_values>"],
                            "backgroundColor": "<single_color_or_array>",
                            "borderColor": "<border_color>",
                            "borderWidth": 1
                        }]
                    },
                    "options": {
                        "responsive": True,
                        "scales": {
                            "x": {"stacked": False, "title": {"display": True, "text": "<x_label>"}},
                            "y": {"stacked": False, "title": {"display": True, "text": "<y_label>"}}
                        },
                        "plugins": {"title": {"display": True, "text": "<title>"}}
                    }
                },
                "rules": "Can have multiple datasets. Each dataset should have different backgroundColor."
            },
            "line": {
                "description": "LINE Chart - Time series or sequential data, supports multiple lines",
                "json_structure": {
                    "chartType": "line",
                    "data": {
                        "labels": ["<time_or_category_labels>"],
                        "datasets": [{
                            "label": "<series_name>",
                            "data": ["<numeric_values>"],
                            "borderColor": "<line_color>",
                            "backgroundColor": "<fill_color_with_transparency>",
                            "fill": False,
                            "tension": 0.1
                        }]
                    },
                    "options": {
                        "responsive": True,
                        "scales": {
                            "x": {"type": "<category_or_time>", "title": {"display": True, "text": "<x_label>"}},
                            "y": {"title": {"display": True, "text": "<y_label>"}}
                        },
                        "plugins": {"title": {"display": True, "text": "<title>"}}
                    }
                },
                "rules": "If datetime present, set x scale type to 'time'. Multiple datasets create multiple lines."
            },
            "area chart": {
                "description": "AREA Chart - Line chart with filled area",
                "json_structure": {
                    "chartType": "line",
                    "data": {
                        "labels": ["<x_labels>"],
                        "datasets": [{
                            "label": "<series_name>",
                            "data": ["<values>"],
                            "backgroundColor": "<color_with_alpha>",
                            "borderColor": "<border_color>",
                            "fill": True
                        }]
                    },
                    "options": {"responsive": True, "scales": {"x": {}, "y": {}}, "plugins": {"title": {"display": True}}}
                },
                "rules": "Same as line chart but MUST have fill: true and backgroundColor with transparency (rgba with alpha < 1)"
            },
            "scatter": {
                "description": "SCATTER Chart - Requires object format {x, y} for each point",
                "json_structure": {
                    "chartType": "scatter",
                    "data": {
                        "datasets": [{
                            "label": "<series_name>",
                            "data": [{"x": "<x_value>", "y": "<y_value>"}, {"x": "<x_value>", "y": "<y_value>"}],
                            "backgroundColor": "<point_color>"
                        }]
                    },
                    "options": {
                        "responsive": True,
                        "scales": {
                            "x": {"type": "linear", "title": {"display": True, "text": "<x_label>"}},
                            "y": {"type": "linear", "title": {"display": True, "text": "<y_label>"}}
                        },
                        "plugins": {"title": {"display": True, "text": "<title>"}}
                    }
                },
                "rules": "CRITICAL: data must be array of objects {{x: num, y: num}}. NO labels array for scatter charts."
            },
            "bubble chart": {
                "description": "BUBBLE Chart - Each point needs {x, y, r} where r is radius",
                "json_structure": {
                    "chartType": "bubble",
                    "data": {
                        "datasets": [{
                            "label": "<series_name>",
                            "data": [{"x": "<x>", "y": "<y>", "r": "<radius>"}, {"x": "<x>", "y": "<y>", "r": "<radius>"}],
                            "backgroundColor": "<color>"
                        }]
                    },
                    "options": {
                        "responsive": True,
                        "scales": {
                            "x": {"type": "linear", "title": {"display": True}},
                            "y": {"type": "linear", "title": {"display": True}}
                        },
                        "plugins": {"title": {"display": True}}
                    }
                },
                "rules": "CRITICAL: Each data point MUST be {{x: num, y: num, r: num}}. r determines bubble size. No labels array."
            },
            "radar": {
                "description": "RADAR Chart - Multiple axes with data array matching labels length",
                "json_structure": {
                    "chartType": "radar",
                    "data": {
                        "labels": ["<axis1>", "<axis2>", "<axis3>", "<axis4>"],
                        "datasets": [{
                            "label": "<series_name>",
                            "data": ["<value_for_each_axis>"],
                            "backgroundColor": "<color_with_alpha>",
                            "borderColor": "<border_color>",
                            "borderWidth": 2
                        }]
                    },
                    "options": {"responsive": True, "plugins": {"title": {"display": True}}}
                },
                "rules": "data array length MUST equal labels array length. Each value corresponds to one axis."
            },
            "polar": {
                "description": "POLAR AREA Chart - Similar to pie but different visual style",
                "json_structure": {
                    "chartType": "polarArea",
                    "data": {
                        "labels": ["<categories>"],
                        "datasets": [{
                            "data": ["<values>"],
                            "backgroundColor": ["<color_per_segment>"]
                        }]
                    },
                    "options": {"responsive": True, "plugins": {"title": {"display": True}}}
                }
            },
            "histogram": {
                "description": "HISTOGRAM - Bin numeric data and show frequency as bar chart",
                "json_structure": {
                    "chartType": "histogram",
                    "data": {
                        "labels": ["<bin_range1>", "<bin_range2>", "<bin_range3>"],
                        "datasets": [{
                            "label": "Frequency",
                            "data": ["<frequency_values>"],
                            "backgroundColor": "<color>"
                        }]
                    },
                    "options": {"responsive": True, "plugins": {"title": {"display": True, "text": "Histogram"}}}
                },
                "rules": "Bin the numeric data into ranges, count frequency in each bin. Use histogram chartType. Bin ranges should be labels, frequency counts should be data values."
            },
            "heatmap": {
                "description": "HEATMAP - 2D data visualization with color intensity",
                "json_structure": {
                    "chartType": "heatmap",
                    "data": {
                        "labels": ["<row_labels>"],
                        "datasets": [{
                            "label": "<column_name>",
                            "data": ["<values>"],
                            "backgroundColor": "<color>"
                        }]
                    },
                    "options": {"responsive": True, "scales": {"x": {"stacked": False}, "y": {"stacked": False}}, "plugins": {"title": {"display": True}}}
                },
                "rules": "Use heatmap chartType. Create grouped bar chart structure with multiple datasets representing different metrics. Use ACTUAL column names from query result for dataset labels and axis labels (not generic 'Values'). Frontend should render with color gradient/intensity based on values."
            },
            "box plot": {
                "description": "BOX PLOT - Distribution statistics (min, Q1, median, Q3, max)",
                "json_structure": {
                    "chartType": "boxplot",
                    "data": {
                        "labels": ["<category_names>"],
                        "datasets": [
                            {"label": "Min", "data": ["<min_values>"], "backgroundColor": "<color>"},
                            {"label": "Q1", "data": ["<q1_values>"], "backgroundColor": "<color>"},
                            {"label": "Median", "data": ["<median_values>"], "backgroundColor": "<color>"},
                            {"label": "Q3", "data": ["<q3_values>"], "backgroundColor": "<color>"},
                            {"label": "Max", "data": ["<max_values>"], "backgroundColor": "<color>"}
                        ]
                    },
                    "options": {"responsive": True, "scales": {"x": {"stacked": True}, "y": {}}, "plugins": {"title": {"display": True}}}
                },
                "rules": "Use boxplot chartType. Calculate quartiles (Min, Q1, Median, Q3, Max) from ACTUAL numeric data in query result. These statistical labels (Min, Q1, Median, Q3, Max) are CORRECT and should be used. Structure as stacked/grouped bar chart with 5 datasets if frontend doesn't support native boxplot. Use actual category names from query result for x-axis labels (e.g., dates, machine names)."
            },
            "gauge": {
                "description": "GAUGE Chart - Circular gauge/speedometer using doughnut",
                "json_structure": {
                    "chartType": "doughnut",
                    "data": {
                        "labels": ["<segment_labels>"],
                        "datasets": [{
                            "data": ["<segment_values>"],
                            "backgroundColor": ["<colors>"]
                        }]
                    },
                    "options": {"responsive": True, "cutout": "80%", "plugins": {"title": {"display": True}}}
                },
                "rules": "Use doughnut chart with large cutout percentage. Display current value vs total range."
            },
            "waterfall": {
                "description": "WATERFALL Chart - Cumulative values as stacked bar",
                "json_structure": {
                    "chartType": "bar",
                    "data": {
                        "labels": ["<steps>"],
                        "datasets": [{
                            "label": "Values",
                            "data": ["<cumulative_or_delta_values>"],
                            "backgroundColor": "<colors_array>"
                        }]
                    },
                    "options": {"responsive": True, "scales": {"x": {"stacked": False}, "y": {}}, "plugins": {"title": {"display": True}}}
                }
            },
            "candlestick": {
                "description": "CANDLESTICK Chart - OHLC data format",
                "json_structure": {
                    "chartType": "bar",
                    "data": {
                        "labels": ["<dates>"],
                        "datasets": [
                            {"label": "Open", "data": ["<open_values>"], "backgroundColor": "<color>"},
                            {"label": "High", "data": ["<high_values>"], "backgroundColor": "<color>"},
                            {"label": "Low", "data": ["<low_values>"], "backgroundColor": "<color>"},
                            {"label": "Close", "data": ["<close_values>"], "backgroundColor": "<color>"}
                        ]
                    },
                    "options": {"responsive": True, "scales": {"x": {}, "y": {}}, "plugins": {"title": {"display": True}}}
                },
                "rules": "Requires Open, High, Low, Close columns. Structure as grouped bar chart with 4 datasets."
            },
            "violin plot": {
                "description": "VIOLIN PLOT - Distribution visualization similar to box plot but shows density",
                "json_structure": {
                    "chartType": "bar",
                    "data": {
                        "labels": ["<category_names>"],
                        "datasets": [
                            {"label": "Min", "data": ["<min_values>"], "backgroundColor": "<color>"},
                            {"label": "Q1", "data": ["<q1_values>"], "backgroundColor": "<color>"},
                            {"label": "Median", "data": ["<median_values>"], "backgroundColor": "<color>"},
                            {"label": "Q3", "data": ["<q3_values>"], "backgroundColor": "<color>"},
                            {"label": "Max", "data": ["<max_values>"], "backgroundColor": "<color>"}
                        ]
                    },
                    "options": {"responsive": True, "scales": {"x": {"stacked": False}, "y": {}}, "plugins": {"title": {"display": True}}}
                },
                "rules": "Similar to box plot. Calculate quartiles from ACTUAL query result data. Use actual column names, not template labels. Use grouped bar chart to represent distribution."
            },
            "combo": {
                "description": "COMBO Chart - Combination of bar and line charts in one visualization",
                "json_structure": {
                    "chartType": "bar",
                    "data": {
                        "labels": ["<x_axis_labels>"],
                        "datasets": [
                            {
                                "type": "bar",
                                "label": "<bar_series_name>",
                                "data": ["<bar_values>"],
                                "backgroundColor": "<bar_color>",
                                "yAxisID": "y"
                            },
                            {
                                "type": "line",
                                "label": "<line_series_name>",
                                "data": ["<line_values>"],
                                "borderColor": "<line_color>",
                                "backgroundColor": "<fill_color>",
                                "fill": False,
                                "yAxisID": "y1"
                            }
                        ]
                    },
                    "options": {
                        "responsive": True,
                        "scales": {
                            "x": {"title": {"display": True, "text": "<x_label>"}},
                            "y": {"type": "linear", "position": "left", "title": {"display": True, "text": "<y_label>"}},
                            "y1": {"type": "linear", "position": "right", "title": {"display": True, "text": "<y1_label>"}, "grid": {"drawOnChartArea": False}}
                        },
                        "plugins": {"title": {"display": True, "text": "<title>"}}
                    }
                },
                "rules": "CRITICAL: Mix chart types using 'type' field in datasets. Extract actual column names from query result for dataset labels. Use different y-axes (y, y1) for bar and line if scales differ. NO template example values."
            },
            "treemap": {
                "description": "TREEMAP Chart - Hierarchical data visualization using nested rectangles",
                "json_structure": {
                    "chartType": "bar",
                    "data": {
                        "labels": ["<category_labels>"],
                        "datasets": [{
                            "label": "<series_name>",
                            "data": ["<size_values>"],
                            "backgroundColor": ["<color_per_category>"]
                        }]
                    },
                    "options": {"responsive": True, "plugins": {"title": {"display": True, "text": "Treemap"}}}
                },
                "rules": "Use bar chart to represent hierarchical data from query result. Extract actual category labels and size values from query result. Use different colors for each category."
            },
            "funnel": {
                "description": "FUNNEL Chart - Sequential stages showing progressive reduction",
                "json_structure": {
                    "chartType": "bar",
                    "data": {
                        "labels": ["<stage1>", "<stage2>", "<stage3>", "<stage4>"],
                        "datasets": [{
                            "label": "Values",
                            "data": ["<stage_values>"],
                            "backgroundColor": ["<color_per_stage>"]
                        }]
                    },
                    "options": {
                        "responsive": True,
                        "indexAxis": "y",
                        "scales": {
                            "x": {"title": {"display": True, "text": "<x_label>"}},
                            "y": {"title": {"display": True, "text": "<y_label>"}}
                        },
                        "plugins": {"title": {"display": True, "text": "Funnel Chart"}}
                    }
                },
                "rules": "Use horizontal bar chart (indexAxis: y) to create funnel effect. Extract actual stage labels and values from query result rows/columns. Do NOT use template examples like 'Stage1', 'Stage2'."
            },
            "stock": {
                "description": "STOCK Chart - Time series of stock prices (OHLC or line)",
                "json_structure": {
                    "chartType": "line",
                    "data": {
                        "labels": ["<dates>"],
                        "datasets": [
                            {
                                "label": "Price",
                                "data": ["<price_values>"],
                                "borderColor": "<color>",
                                "backgroundColor": "<fill_color>",
                                "fill": False
                            }
                        ]
                    },
                    "options": {
                        "responsive": True,
                        "scales": {
                            "x": {"type": "category", "title": {"display": True, "text": "Date"}},
                            "y": {"title": {"display": True, "text": "Price"}}
                        },
                        "plugins": {"title": {"display": True, "text": "Stock Chart"}}
                    }
                },
                "rules": "For simple stock charts, extract actual dates and price values from query result. Use line chart with time on x-axis. For OHLC data, use candlestick chart structure instead. Do NOT use template 'Price' label unless it's an actual column name."
            }
        }
        
        # Prepare the prompt dynamically based on whether chart type is specified
        import json
        if chart_type and chart_type in chart_type_requirements:
            chart_req = chart_type_requirements[chart_type]
            json_structure_str = json.dumps(chart_req['json_structure'], indent=2)
            chart_type_prompt = f"""
            The user has explicitly requested a {chart_type} chart.
            
            {chart_req['description']}
            
            CRITICAL REQUIREMENTS FOR {chart_type.upper()}:
            {chart_req.get('rules', 'Follow the JSON structure exactly as specified.')}
            
            Exact JSON structure template (YOU MUST replace ALL placeholders with ACTUAL data from the query result):
            {json_structure_str}
            
            CRITICAL - USER DATA ONLY: 
            - The above is ONLY a structure template showing the format - ALL VALUES IN IT ARE EXAMPLES/PLACEHOLDERS
            - You MUST extract ALL actual values from the "Query Result" below
            - DO NOT use ANY example/static/placeholder values from the template above (e.g., "Min", "Q1", "Values", "Price", "Stage1", etc.)
            - Replace EVERY placeholder and example value with REAL data from the query result
            - All labels, data values, dataset labels, series names, and titles MUST come from ACTUAL column names and values in the query result
            - For labels like "Min", "Q1", "Median", "Values", "Price", "Stage1": DO NOT use these unless they are actual column names in your query result
            - Extract actual column names and row values - use those instead of any template examples
            - Maintain the same JSON structure and field names, but populate with ONLY real user data from the query result
            """
        elif chart_type:
            chart_type_prompt = f"""The user has explicitly requested a {chart_type} chart. 
            
            IMPORTANT: Use ONLY the actual data from the query result provided below. Do not use any example or static values. Extract all labels, data values, and other information from the actual query result rows and columns. Generate appropriate Chart.js JSON configuration for {chart_type} chart type using the real user data."""
        else:
            chart_type_prompt = """The user has not specified a chart type. 

            MANDATORY: Analyze the ACTUAL SQL query result data structure (from the query result provided below) and intelligently determine the most appropriate chart type based on:
            - Actual number of numeric vs categorical columns in the query result
            - Actual data volume (actual number of rows in the query result)
            - Presence of time-series data (datetime columns in the actual query result)
            - Actual relationships between variables in the query result
            
            Recommended chart types based on actual data structure:
            - Single numeric column with categorical labels: pie or bar
            - Time series data with numeric values: line or area
            - Two numeric variables: scatter
            - Distribution of values: histogram (bin the actual numeric data)
            - Multiple categories with values: bar
            - Relationships/correlations: heatmap or scatter
            
            After determining the chart type from the ACTUAL query result structure, extract ALL data from the query result and generate the configuration using the real user data. Do not use any example or template values."""
        
        # Prepare the prompt with chart-type-specific guidance
        prompt = f"""
        IMPORTANT: Respond within a few seconds to avoid timeout. Return ONLY valid JSON, no markdown, no explanations.
        
        Note: Time values in results are in milliseconds. Convert to readable format if needed for display.
        
        {chart_type_prompt}
        
        SQL Query: {sql_query}
        Query Result: {result}
        
        MANDATORY DATA REQUIREMENTS:
        ⚠️ CRITICAL: You MUST use ONLY the actual data from the "Query Result" above. 
        - Extract ALL values directly from the query result rows/columns ONLY
        - Use the ACTUAL column names from the query result (not template examples like "Min", "Q1", "Values", "Price")
        - Use the ACTUAL numeric values from the query result rows ONLY
        - Use the ACTUAL categorical/text values from the query result rows ONLY
        - DO NOT invent, fabricate, or use example/static/placeholder values
        - DO NOT use template example labels (like "Min", "Q1", "Median", "Values", "Price", "Stage1") unless they are actual column names in the query result
        - DO NOT copy any example values from the JSON structure template - those are only format examples
        - Every label, data point, dataset label, series name, and value MUST come EXCLUSIVELY from the actual query result provided above
        - If calculating statistics (like quartiles for box/violin plots), calculate them from actual query result data, then use those calculated values
        
        Your task:
        1. Parse and analyze the actual query result structure (identify actual columns, data types, actual number of rows)
        2. Extract actual column names from the query result - these will be your labels/axes
        3. Extract actual row data from the query result - these will be your data values
        4. If chart type is specified, use the EXACT JSON structure template for that chart type BUT populate it with ACTUAL data from query result
        5. If chart type not specified, analyze the ACTUAL query result structure to determine best chart type (pie, bar, line, scatter, area chart, histogram, radar, bubble chart, heatmap)
        6. For each data point in your chart, extract the corresponding value from the actual query result rows
        7. Generate unique colors dynamically (use rgba format) - different color for each series/category
        8. For timestamps in the query result (milliseconds), convert to readable date/time format for display
        9. Use actual column names from query result for axis labels
        10. Create chart title based on user query or actual data columns from query result
        
        DATA EXTRACTION INSTRUCTIONS:
        - If query result is a list of dictionaries/objects: extract values using actual keys/column names
        - If query result is a list of lists: identify which index contains which type of data
        - If query result has datetime/timestamp columns: parse and format them appropriately
        - Count the ACTUAL number of rows in the query result - this determines your data array length
        - Identify which columns are numeric (for data values) and which are categorical (for labels)
        - Map actual query result rows to chart data points (one row = one data point or category)
        
        IMPORTANT COLUMN NAME MAPPING:
        - When user mentions "production" in their query (e.g., "last week production", "production data"), it refers to the "total_parts_produced" column in the query result
        - Extract data values from "total_parts_produced" column when user asks about "production"
        - For chart titles, dataset labels, and axis labels: you may use user-friendly terms like "Production" or "Total Parts Produced", but data values MUST come from the "total_parts_produced" column
        
        CRITICAL FORMATTING RULES:
        - Response must be ONLY valid JSON (no markdown code blocks, no ```json or ```)
        - NO explanations or text outside JSON
        - NO comments in JSON
        - NO timestamp prefixes on any lines (pure JSON only)
        - All numeric values must be actual numbers (not strings) extracted from query result
        - All labels must be actual text values from query result (column names or categorical values)
        - Colors must be valid rgba() or hex format (generate dynamically)
        - chartType field must match the actual chart type being generated
        - Use Chart.js v3 format with x/y objects (not v2 xAxes/yAxes arrays) for modern compatibility
        - For scales, use format: "scales": {{"x": {{"type": "category", "title": {{"display": true, "text": "<label>"}}}}, "y": {{"title": {{"display": true, "text": "<label>"}}}}}}
        - For options title, use: "plugins": {{"title": {{"display": true, "text": "<title>"}}}} inside options object
        - For scatter/bubble: extract actual x,y (and r if bubble) values from query result rows, format as array of objects [{{x: actual_value, y: actual_value}}]
        - For pie/doughnut/polarArea: extract actual categorical labels and numeric values from query result, ensure arrays have same length
        - For line/area: if query result has timestamp/datetime column, extract it and set x scale type to "category" or "time"
        - For radar: extract actual axis names and values from query result, ensure data array length equals labels array length
        - For bar/line: extract actual x-axis labels from one column and y-axis values from numeric columns in query result
        
        REMEMBER: 
        - The query result above contains the REAL user data - Extract EVERYTHING from there ONLY
        - Do NOT use ANY example, template, placeholder, or hardcoded values
        - All labels must be actual column names or values from the query result
        - All data values must be actual numbers/text from the query result rows
        - All dataset labels must come from actual column names in the query result (EXCEPTION: For box plots, statistical labels "Min", "Q1", "Median", "Q3", "Max" are CORRECT and should be used)
        - The JSON structure template shows FORMAT only - ignore all example values in it
        
        Generate the JSON configuration now using EXCLUSIVELY actual user data from the query result (no examples, no templates, no placeholders):
        """
        #prompt = f"give the formate required for {chart_type}using {user_que} and also give the explanation of the chart.from {response}"
        prompt = f"prompt:{prompt}"
        #Call the LLM to process the prompt
        response = await self.llm.acomplete(prompt)
        
        # Extract response text
        response_text = response.text if hasattr(response, 'text') else str(response)
        
        # Clean the response to extract pure JSON
        import re
        import json
        
        # Remove timestamp prefixes (format: YYYY-MM-DDTHH:MM:SS.xxxxxxxxxZ at start of line)
        response_text = re.sub(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+Z\s*', '', response_text, flags=re.MULTILINE)
        
        # Remove markdown code blocks if present
        if "```json" in response_text:
            response_text = re.sub(r'```json\s*', '', response_text)
            response_text = re.sub(r'```\s*$', '', response_text, flags=re.MULTILINE)
        elif "```" in response_text:
            response_text = re.sub(r'```[a-z]*\s*', '', response_text)
            response_text = re.sub(r'```\s*$', '', response_text, flags=re.MULTILINE)
        
        # Remove any leading/trailing whitespace
        response_text = response_text.strip()
        
        # Try to extract JSON object if wrapped in other text
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            response_text = json_match.group(0)
        
        # Validate and parse JSON to ensure it's valid
        try:
            parsed_json = json.loads(response_text)
            # Return the clean JSON as a formatted string wrapped in JSON code block
            clean_json = json.dumps(parsed_json, indent=2)
            # Wrap in markdown JSON code block for frontend parsing
            json_with_block = f"```json\n{clean_json}\n```"
            print(f"Successfully generated valid JSON for chart type: {chart_type or 'auto-detected'}")
            return StopEvent(result=json_with_block)
        except json.JSONDecodeError as e:
            print(f"Warning: JSON validation failed: {e}")
            print(f"Response text (first 500 chars): {response_text[:500]}")
            # Try to return cleaned text wrapped in code block anyway, but log the error
            json_with_block = f"```json\n{response_text}\n```"
            return StopEvent(result=json_with_block)
