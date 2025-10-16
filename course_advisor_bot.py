import json
import requests
from openai import OpenAI
from typing import Literal
from pydantic import BaseModel, ValidationError

# Set up Ollama
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
model = "gemma3:1b-it-qat"

class SearchTool(BaseModel):
    tool_name: Literal["search_course_catalog"] = "search_course_catalog"
    thinking: str
    queries: list[str]

# Load the course catalog from Calvin
sections_json_url = "https://cs.calvin.edu/courses/cs/375/25sp/notebooks/AY25FA25_Sections.json"
response = requests.get(sections_json_url)
response.raise_for_status()
sections = response.json()

print(f"Loaded {len(sections)} course sections.")

# The course advisor bot
def course_advisor_bot(user_query: str):
    """
    Takes a user's question and finds relevant courses.
    """
    PROMPT_TEMPLATE = f"""
You're a tool that finds courses based on a user's request.
Your response must be a JSON object that follows this structure:

The output should be JSON with the following schema: {json.dumps(SearchTool.model_json_schema())}

Example search:
User: "What's the capital of France?"
Response: {{
  "tool_name": "search_course_catalog",
  "thinking": "The user is asking a basic geography question.",
  "queries": [
    "capital of France"
  ]
}}

Notes:
- Before responding, write a short thought about what kinds of courses might be relevant to the user's interest.
- Assume that queries will be run against a specific course catalog, so avoid general terms like "course" or "department".
- Ensure that each query would match the title or description of one or more specific courses in an undergraduate program
- Think about the most relevant keywords for courses.
- Only use terms that would be found in a course catalog, like abbreviations or course numbers.
- Make sure each query could match a specific course.

Now, respond to this user query:
User: "{user_query}"
"""
    
    # call the LLM
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": PROMPT_TEMPLATE},
        ],
        response_format={"type": "json_object"}
    )

    # parses the LLM's response
    raw_json_string = completion.choices[0].message.content
    parsed_output = SearchTool.model_validate_json(raw_json_string)

    print("\nLLM's thought process:")
    print(parsed_output.thinking)
    
    print("\nSearching for courses...")
    found_courses = []
    for query in parsed_output.queries:
        for section in sections:
            # Use .get() to check for the keys
            title = section.get('SectionTitle', '')
            description = section.get('CourseDescription', '')
            
            # For possible case-insensitive search
            if query.lower() in title.lower() or query.lower() in description.lower():
                found_courses.append(section)

    if found_courses:
        print("\nHere are some relevant courses:")
        unique_courses = {course['SectionName'] for course in found_courses}
        for course_name in unique_courses:
            print(f"- {course_name}")
    else:
        print("\nDidn't find any courses for that search.")

# To run the program
print("\nHello! I'm your AI course advisor bot. Ask me a question about courses, or type 'exit' to quit.")
while True:
    user_input = input("\nYour question: ")
    if user_input.lower() == 'exit':
        break
    course_advisor_bot(user_input)

print("Exited successfully.")