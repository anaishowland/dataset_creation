#!/usr/bin/env python3
"""
Unified Task Processor

This script processes a CSV file with tasks and websites, and can generate three types of outputs:
1. subCategory: Categorizes tasks into 12 predefined categories
2. login: Determines if login is required ("yes" or "no")  
3. tags: Applies multiple tags from a hierarchical taxonomy (JSON array)

Supports multiple LLM providers: OpenAI (GPT-5), Anthropic (Claude), and Google (Gemini).

Usage:
    python task_categorization.py --subcategory=true --login=true --tags=false --input tasks.csv --model gpt-5
    python task_categorization.py --subcategory=false --login=true --tags=true --input tasks.csv --model claude-sonnet-4-5-20250929
    python task_categorization.py --subcategory=true --login=true --tags=true --input tasks.csv --model gemini-2.5-pro

Arguments:
    --subcategory=true/false : Enable/disable subcategory generation
    --login=true/false       : Enable/disable login requirement detection
    --tags=true/false        : Enable/disable tag generation
    --input                  : Input CSV file path (default: tasks.csv)
    --model                  : LLM model to use (default: gpt-5)
    --task-col              : Column name containing the task text (auto-detected if omitted)
    --website-col           : Column name containing the website/url (auto-detected if omitted)
    --tags-file             : Path to tags taxonomy CSV file (default: tags_taxonomy.csv)
    
Input CSV format:
    task,website
    Navigate to the product page...,http://example.com
    Search for...,http://news.com
    
Output columns added:
    - subCategory: One of 12 predefined categories (if enabled)
    - login: "yes" or "no" (if enabled)
    - tags: JSON array of tags (if enabled)

The script will:
- Skip rows where specific fields are already filled
- Process each field independently 
- Resume from where it left off
- Save progress every 10 rows
- Never overwrite existing data
"""

import pandas as pd
import os
import json
import time
import argparse
import logging
from typing import List, Dict, Optional, Tuple
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Global LLM client (initialized in main based on --model)
llm = None


class LLMClient:
    """Unified interface for multiple LLM providers."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.provider = self._detect_provider(model_name)
        self.client = self._initialize_client()

    def _detect_provider(self, model_name: str) -> str:
        """Detect provider based on model name."""
        model_lower = model_name.lower()
        if model_lower.startswith('gpt'):
            return 'openai'
        elif model_lower.startswith('claude'):
            return 'anthropic'
        elif model_lower.startswith('gemini'):
            return 'gemini'
        else:
            raise ValueError(f"Unsupported model: {model_name}. Use gpt-*, claude-*, or gemini-* models.")

    def _initialize_client(self):
        """Initialize the appropriate client based on provider."""
        if self.provider == 'openai':
            from openai import OpenAI
            api_key = os.getenv('OPENAI_API_KEY')
            if not api_key:
                raise RuntimeError('OPENAI_API_KEY not found in environment. Please set it in .env file.')
            return OpenAI(api_key=api_key)
        
        elif self.provider == 'anthropic':
            import anthropic
            api_key = os.getenv('ANTHROPIC_API_KEY')
            if not api_key:
                raise RuntimeError('ANTHROPIC_API_KEY not found in environment. Please set it in .env file.')
            return anthropic.Anthropic(api_key=api_key)
        
        elif self.provider == 'gemini':
            import google.generativeai as genai
            api_key = os.getenv('GEMINI_API_KEY')
            if not api_key:
                raise RuntimeError('GEMINI_API_KEY not found in environment. Please set it in .env file.')
            genai.configure(api_key=api_key)
            return genai.GenerativeModel(self.model_name)

    def generate_text(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate text using the selected provider."""
        if self.provider == 'openai':
            # For GPT-5, use the Responses API
            if self.model_name.lower().startswith('gpt-5'):
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                
                response = self.client.responses.create(
                    model=self.model_name,
                    input=messages,
                )
                # Get output text from Responses API
                text = getattr(response, 'output_text', None)
                if text is None:
                    try:
                        text = response.output[0].content[0].text
                    except Exception:
                        text = ""
                return text.strip()
            else:
                # For GPT-4 and other models, use standard Chat API
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                )
                return response.choices[0].message.content.strip()
        
        elif self.provider == 'anthropic':
            # Claude uses system parameter separately
            kwargs = {"model": self.model_name, "max_tokens": 2000, "messages": [{"role": "user", "content": prompt}]}
            if system_prompt:
                kwargs["system"] = system_prompt
            
            response = self.client.messages.create(**kwargs)
            return response.content[0].text.strip()
        
        elif self.provider == 'gemini':
            # Gemini doesn't have explicit system prompts, so prepend it to the user prompt
            full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
            response = self.client.generate_content(full_prompt)
            return response.text.strip()


# Category definitions for subcategory classification
CATEGORIES = {
    "Search & Research": "Tasks centered on information lookup and fact-finding. Examples: using search engines (Google, Bing), querying Wikipedia, academic database searches",
    "Social Media & Communication": "Tasks involving posting, messaging, or interacting on social platforms. Examples: browsing feeds on YouTube, Twitter, Facebook; sending or organizing emails; commenting on LinkedIn",
    "Shopping & E-commerce": "Tasks around product discovery, comparison, and purchasing. Examples: searching for items on Amazon or eBay; checking product specs; placing items in a cart",
    "News & Media": "Tasks that involve consuming current events, articles, videos, or podcasts. Examples: reading articles on news sites (NYTimes, Google News); watching clips on news YouTube channels; subscribing to RSS feeds",
    "Entertainment & Leisure": "Tasks for streaming, gaming, or general entertainment. Examples: playing videos on Netflix or YouTube; browsing game catalogs on Steam; listening to Spotify",
    "Navigation & Maps": "Tasks related to routes, locations, and geographical information. Examples: looking up directions on Google Maps; finding nearby points of interest on Yelp; checking transit schedules",
    "Utilities & Tools": "Tasks that use web-based utilities or productivity tools. Examples: translating text with Google Translate; editing a doc on Google Drive; using an online PDF compressor",
    "Finance & Banking": "Tasks involving account management, budgeting, or market data. Examples: checking balances on a banking portal; viewing stock prices on Yahoo Finance; paying bills online",
    "Education & Learning": "Tasks tied to courses, tutorials, or skill development. Examples: watching a tutorial on Coursera or Khan Academy; answering quizzes on Quizlet; accessing course materials on Moodle",
    "Health & Wellness": "Tasks related to medical information, fitness tracking, or telehealth. Examples: researching symptoms on WebMD; logging workouts on Strava; joining a telemedicine appointment",
    "Development & Tech Services": "Tasks for code repositories, APIs, or developer portals. Examples: browsing GitHub issues; deploying to Netlify; querying an API's documentation",
    "Other / Miscellaneous": "For anything that doesn't fit cleanly—e.g., checking site status, privacy settings, or miscellaneous admin tasks"
}


def load_tag_taxonomy(tags_file: str = 'tags_taxonomy.csv'):
    """Load the tag taxonomy from the Tags CSV file"""
    try:
        tags_df = pd.read_csv(tags_file)
        
        # Create a dictionary mapping for easy lookup
        tag_mapping = {}
        for _, row in tags_df.iterrows():
            tag1 = row['Tag1']
            tag2 = row['Tag2']
            definition = row['Definition']
            
            if tag1 not in tag_mapping:
                tag_mapping[tag1] = {}
            
            tag_mapping[tag1][tag2] = definition
        
        logger.info(f"Loaded {len(tag_mapping)} top-level tags from {tags_file}")
        return tag_mapping
    except FileNotFoundError:
        logger.error(f"{tags_file} not found. Tags functionality will be disabled.")
        return {}
    except Exception as e:
        logger.error(f"Error loading tag taxonomy: {e}")
        return {}


def get_category_prompt(task: str, website: str) -> str:
    """Generate prompt for categorizing a task into subcategories."""
    categories_text = "\n".join([f"- {cat}: {desc}" for cat, desc in CATEGORIES.items()])
    
    return f"""Please categorize the following web browsing task into one of the predefined categories.

Task: {task}
Website: {website}

Available categories:
{categories_text}

Please respond with ONLY the category name (e.g., "Search & Research" or "Social Media & Communication"). 
If none of the categories fit well, use "Other / Miscellaneous"."""


def get_login_requirement_prompt(task: str, website: str) -> str:
    """Generate prompt for determining login requirement."""
    return f"""For the following web browsing task, determine if a user account/login is REQUIRED to perform this specific task.

Task: {task}
Website: {website}

Consider:
- Can this task be performed by anyone visiting the website without creating an account?
- Does the task involve personal data, posting content, or accessing user-specific features?
- Is login optional but the task can still be completed without it?

Respond with ONLY "yes" if login is required, or "no" if the task can be completed without logging in."""


def create_tag_prompt(tag_mapping: dict) -> str:
    """Create a comprehensive prompt with all available tags"""
    prompt = "You are a task categorization expert. Your job is to categorize web browsing tasks into the most appropriate tags from the following taxonomy:\n\n"
    
    for tag1, subcategories in tag_mapping.items():
        prompt += f"## {tag1}\n"
        for tag2, definition in subcategories.items():
            prompt += f"- {tag2}: {definition}\n"
        prompt += "\n"
    
    prompt += """
IMPORTANT RULES:
1. A task can have MULTIPLE tags if it involves multiple activities
2. Only select tags that are directly relevant to the task
3. Be specific - prefer the most specific subcategory (Tag2) when possible
4. If a task doesn't fit any category well, use the most appropriate one
5. Return ONLY the tag names as a JSON array, no explanations

Example outputs:
- ["Information Retrieval & Analysis:Search", "Information Retrieval & Analysis:Research"]
- ["Transactional Operations:Shopping"]
- ["Navigation & Workflow Control:Navigation", "Information Retrieval & Analysis:Extraction"]

Now categorize the following task:"""
    
    return prompt


def call_llm_api(prompt: str, system_prompt: Optional[str] = None, max_retries: int = 3) -> Optional[str]:
    """Call selected LLM with retry logic."""
    global llm
    if llm is None:
        logger.error("LLM client is not initialized")
        return None
    for attempt in range(max_retries):
        try:
            return llm.generate_text(prompt, system_prompt)
        except Exception as e:
            logger.warning(f"API call failed (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return None


def get_subcategory(task: str, website: str) -> str:
    """Get subcategory for a task."""
    system_prompt = "You are a precise categorization assistant. Always respond with only the category name, nothing else."
    prompt = get_category_prompt(task, website)
    category = call_llm_api(prompt, system_prompt)
    
    if category and category in CATEGORIES:
        return category
    elif category:
        logger.warning(f"Invalid category returned: {category}")
        return "Other / Miscellaneous"
    else:
        logger.error("Failed to get category")
        return "Other / Miscellaneous"


def get_login_requirement(task: str, website: str) -> str:
    """Get login requirement for a task."""
    system_prompt = "You are a precise assistant. Always respond with only 'yes' or 'no', nothing else."
    prompt = get_login_requirement_prompt(task, website)
    login_req = call_llm_api(prompt, system_prompt)
    
    if login_req and login_req.lower() in ['yes', 'no']:
        return login_req.lower()
    elif login_req:
        logger.warning(f"Invalid login requirement returned: {login_req}")
        return "no"  # Default to no if unclear
    else:
        logger.error("Failed to get login requirement")
        return "no"  # Default to no if API fails


def get_tags(task: str, website: str, tag_mapping: dict) -> List[str]:
    """Get tags for a task."""
    if not tag_mapping:
        logger.warning("No tag mapping available")
        return []
    
    base_prompt = create_tag_prompt(tag_mapping)
    full_prompt = f"{base_prompt}\n\nTask: {task}\nWebsite: {website}\n\nReturn the appropriate tags as a JSON array:"
    system_prompt = "You are a precise assistant. Always respond with only a JSON array, nothing else."
    
    try:
        response_text = call_llm_api(full_prompt, system_prompt) or ''
        
        # Remove code block markers if present
        if response_text.startswith('```json') and response_text.endswith('```'):
            response_text = response_text[7:-3].strip()
        elif response_text.startswith('```') and response_text.endswith('```'):
            response_text = response_text[3:-3].strip()
        
        # Try to parse as JSON
        try:
            tags = json.loads(response_text)
            if isinstance(tags, list):
                return tags
            else:
                logger.warning(f"Response is not a list: {response_text}")
                return []
        except json.JSONDecodeError:
            # If JSON parsing fails, try to extract tags from text
            logger.warning(f"Failed to parse JSON: {response_text}")
            import re
            tag_pattern = r'["\']([^"\']*:[^"\']*)["\']'
            matches = re.findall(tag_pattern, response_text)
            return matches if matches else []
                
    except Exception as e:
        logger.error(f"Error getting tags: {e}")
        return []


def is_field_empty(value) -> bool:
    """Check if a field is empty or needs processing."""
    if pd.isna(value):
        return True
    if isinstance(value, str):
        value = value.strip()
        if value == '' or value == '[]' or value.endswith(','):
            return True
    return False


def _resolve_columns(df: pd.DataFrame, task_col_arg: Optional[str], website_col_arg: Optional[str]) -> Tuple[str, Optional[str]]:
    """Resolve task and website column names from the dataframe using args and common aliases."""
    columns_lower_to_actual = {c.lower(): c for c in df.columns}

    def pick(name: Optional[str], aliases: List[str]) -> Optional[str]:
        if name and name in df.columns:
            return name
        if name and name.lower() in columns_lower_to_actual:
            return columns_lower_to_actual[name.lower()]
        for alias in aliases:
            if alias in df.columns:
                return alias
            if alias.lower() in columns_lower_to_actual:
                return columns_lower_to_actual[alias.lower()]
        return None

    task_col = pick(task_col_arg, [
        'task', 'Task', 'name', 'title', 'instruction', 'description'
    ])
    website_col = pick(website_col_arg, [
        'website', 'Website', 'site', 'domain', 'url', 'link'
    ])

    if not task_col:
        raise KeyError("Could not find a task column. Provide --task-col or ensure one of ['task','name','title','instruction','description'] exists.")

    return task_col, website_col


def process_tasks(input_file: str, enable_subcategory: bool, enable_login: bool, enable_tags: bool,
                  task_col_arg: Optional[str] = None, website_col_arg: Optional[str] = None,
                  tags_file: str = 'tags_taxonomy.csv'):
    """Process the tasks CSV file and add requested columns."""
    
    # Check if API key is available for selected provider
    global llm
    if llm is None:
        logger.error("LLM client is not initialized")
        return
    
    # Check if input file exists
    if not os.path.exists(input_file):
        logger.error(f"{input_file} not found")
        return
    
    # Load tag taxonomy if tags are enabled
    tag_mapping = {}
    if enable_tags:
        tag_mapping = load_tag_taxonomy(tags_file)
        if not tag_mapping:
            logger.warning("Tag taxonomy not loaded. Tags will be disabled.")
            enable_tags = False
    
    # Read the CSV file
    df = pd.read_csv(input_file)
    logger.info(f"Loaded {len(df)} rows from {input_file}")

    # Resolve task/website columns (auto-detect common aliases)
    try:
        task_col, website_col = _resolve_columns(df, task_col_arg, website_col_arg)
        logger.info(f"Using columns - task: '{task_col}'" + (f", website: '{website_col}'" if website_col else ", website: <none>"))
    except Exception as e:
        logger.error(str(e))
        return
    
    # Add columns if they don't exist
    if enable_subcategory and 'subCategory' not in df.columns:
        df['subCategory'] = ''
    if enable_login and 'login' not in df.columns:
        df['login'] = ''
    if enable_tags and 'tags' not in df.columns:
        df['tags'] = ''
    
    total_tasks = len(df)
    processed_count = 0
    
    for index, row in df.iterrows():
        task = row[task_col]
        website = row[website_col] if website_col and website_col in df.columns else ''
        
        # Skip if task is invalid
        if pd.isna(task) or not isinstance(task, str) or task.strip() == '':
            logger.warning(f"Skipping row {index + 1} - invalid task data: {task}")
            continue
        
        logger.info(f"Processing task {index + 1}/{total_tasks}: {task[:100]}...")
        
        row_updated = False
        
        # Process subcategory if enabled and field is empty
        if enable_subcategory and is_field_empty(row.get('subCategory', '')):
            logger.info(f"  Getting subcategory...")
            subcategory = get_subcategory(task, website)
            df.at[index, 'subCategory'] = subcategory
            logger.info(f"  Subcategory: {subcategory}")
            row_updated = True
        elif enable_subcategory:
            logger.info(f"  Subcategory already filled: {row['subCategory']}")
        
        # Process login requirement if enabled and field is empty
        if enable_login and is_field_empty(row.get('login', '')):
            logger.info(f"  Getting login requirement...")
            login_req = get_login_requirement(task, website)
            df.at[index, 'login'] = login_req
            logger.info(f"  Login required: {login_req}")
            row_updated = True
        elif enable_login:
            logger.info(f"  Login already filled: {row['login']}")
        
        # Process tags if enabled and field is empty
        if enable_tags and is_field_empty(row.get('tags', '')):
            logger.info(f"  Getting tags...")
            tags = get_tags(task, website, tag_mapping)
            df.at[index, 'tags'] = json.dumps(tags)
            logger.info(f"  Tags: {tags}")
            row_updated = True
        elif enable_tags:
            logger.info(f"  Tags already filled: {row['tags']}")
        
        if row_updated:
            processed_count += 1
        
        # Save progress every 10 rows
        if (index + 1) % 10 == 0:
            df.to_csv(input_file, index=False)
            logger.info(f"Saved progress at task {index + 1}")
        
        # Rate limiting
        time.sleep(1)
    
    # Final save
    df.to_csv(input_file, index=False)
    logger.info(f"Processing completed! Updated {processed_count} tasks.")


def main():
    """Main function with command line argument parsing."""
    parser = argparse.ArgumentParser(
        description='Unified Task Processor - Process tasks with toggleable subcategory, login, and tags generation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Using GPT-5
  python task_categorization.py --subcategory=true --login=true --tags=false --input tasks.csv --model gpt-5
  
  # Using Claude
  python task_categorization.py --subcategory=false --login=true --tags=true --input tasks.csv --model claude-sonnet-4-5-20250929
  
  # Using Gemini with all features
  python task_categorization.py --subcategory=true --login=true --tags=true --input tasks.csv --model gemini-2.5-pro

Required environment variables (in .env file):
  - OPENAI_API_KEY (for GPT models)
  - ANTHROPIC_API_KEY (for Claude models)
  - GEMINI_API_KEY (for Gemini models)
        """
    )
    
    parser.add_argument('--subcategory', type=str, choices=['true', 'false'], required=True,
                       help='Enable/disable subcategory generation (true/false)')
    parser.add_argument('--login', type=str, choices=['true', 'false'], required=True,
                       help='Enable/disable login requirement detection (true/false)')
    parser.add_argument('--tags', type=str, choices=['true', 'false'], required=True,
                       help='Enable/disable tag generation (true/false)')
    parser.add_argument('--input', type=str, default='tasks.csv',
                       help='Input CSV file (default: tasks.csv)')
    parser.add_argument('--model', type=str, default='gpt-5',
                        help='LLM model to use (e.g., gpt-5, claude-sonnet-4-5-20250929, gemini-2.5-pro)')
    parser.add_argument('--task-col', type=str, default=None,
                        help='Column name containing the task text (auto-detected if omitted)')
    parser.add_argument('--website-col', type=str, default=None,
                        help='Column name containing the website/url (auto-detected if omitted)')
    parser.add_argument('--tags-file', type=str, default='tags_taxonomy.csv',
                        help='Path to tags taxonomy CSV file (default: tags_taxonomy.csv)')
    
    args = parser.parse_args()
    
    # Convert string arguments to boolean
    enable_subcategory = args.subcategory.lower() == 'true'
    enable_login = args.login.lower() == 'true'
    enable_tags = args.tags.lower() == 'true'
    
    # Validate that at least one option is enabled
    if not any([enable_subcategory, enable_login, enable_tags]):
        logger.error("At least one processing option must be enabled (subcategory, login, or tags)")
        return
    
    logger.info(f"Starting processing with options:")
    logger.info(f"  Subcategory: {enable_subcategory}")
    logger.info(f"  Login: {enable_login}")
    logger.info(f"  Tags: {enable_tags}")
    logger.info(f"  Input file: {args.input}")
    logger.info(f"  Model: {args.model}")
    
    try:
        # Initialize global LLM client
        global llm
        llm = LLMClient(args.model)
        logger.info(f"Initialized {llm.provider} provider with model {args.model}")
        
        process_tasks(
            args.input,
            enable_subcategory,
            enable_login,
            enable_tags,
            task_col_arg=args.task_col,
            website_col_arg=args.website_col,
            tags_file=args.tags_file,
        )
    except KeyboardInterrupt:
        logger.info("\nProcess interrupted by user. Progress has been saved.")
    except Exception as e:
        logger.error(f"Error: {e}")
        raise


if __name__ == "__main__":
    main()

