#!/usr/bin/env python3
"""
Task Generator for Web Browsing Benchmarks

This script generates unique, intemporal web browsing tasks for a list of websites.
Supports multiple LLM providers: OpenAI (GPT-5), Anthropic (Claude), and Google (Gemini).

Usage:
    python task_generation.py --input websites.csv --output tasks.csv --model gpt-5
    python task_generation.py --input websites.csv --output tasks.csv --model claude-sonnet-4-5-20250929
    python task_generation.py --input websites.csv --output tasks.csv --model gemini-2.5-pro
    
Arguments:
    --input: Path to input CSV with website list (requires 'Domain' column)
    --output: Path to output CSV file (default: generated_tasks.csv)
    --model: LLM model to use (default: gpt-5)
    --tasks-per-site: Number of tasks to generate per website (default: 15)
    --categorize: Automatically categorize generated tasks (requires task_categorization.py)
    
Input CSV format:
    Domain
    example.com
    news.com
    github.com
    
Output CSV format:
    Website,Task
    http://example.com,Navigate to the product page...
    http://example.com,Search for...
"""

import os
import csv
import time
import argparse
import logging
from typing import List, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class LLMProvider:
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
        
        return None
    
    def generate(self, prompt: str, max_tokens: int = 2000) -> str:
        """Generate text using the selected provider."""
        if self.provider == 'openai':
            # For GPT-5, use the Responses API
            if self.model_name.lower().startswith('gpt-5'):
                response = self.client.responses.create(
                    model=self.model_name,
                    input=[
                        {"role": "system", "content": "You are a helpful assistant that generates specific, actionable web browsing tasks."},
                        {"role": "user", "content": prompt}
                    ],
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
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant that generates specific, actionable web browsing tasks."},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=max_tokens,
                    n=1,
                )
                return response.choices[0].message.content.strip()
        
        elif self.provider == 'anthropic':
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=max_tokens,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            return response.content[0].text.strip()
        
        elif self.provider == 'gemini':
            response = self.client.generate_content(prompt)
            return response.text.strip()


def generate_tasks_for_website(
    llm: LLMProvider,
    website_url: str,
    num_tasks: int = 15,
    max_retries: int = 3,
    retry_delay: int = 5
) -> List[str]:
    """
    Generates unique, intemporal tasks for a given website using selected LLM.
    
    Args:
        llm: LLMProvider instance
        website_url: URL of the website
        num_tasks: Number of tasks to generate (default: 15)
        max_retries: Maximum number of retry attempts (default: 3)
        retry_delay: Initial delay between retries in seconds (default: 5)
    
    Returns:
        List of generated tasks
    """
    prompt = f"""Generate {num_tasks} unique and specific web browsing tasks for the website: {website_url}.

Analyze the website internally to understand its purpose (e.g., e-commerce, news, social media, etc.) and generate appropriate tasks.

IMPORTANT INSTRUCTIONS:
1. Output ONLY the tasks as a numbered list. Do NOT include any analysis, headers, or explanations.
2. The tasks must be intemporal (no specific dates or events).
3. The tasks must be achievable without logging into the website.
4. The tasks must be unique to this website and not repetitions of generic tasks.
5. The tasks must be independent of each other.
6. The tasks should be detailed and specific, similar to the example below.
7. Do not repeat tasks within the list.

Example of a good task:
On the product details page for the "Black & Decker Power Tool Combo Kit," list its specifications including dimensions, voltage, and warranty information.

OUTPUT FORMAT:
Return ONLY a numbered list of tasks, nothing else. No headers, no analysis text, no explanations.

1. [Task 1]
2. [Task 2]
3. [Task 3]
...

Generate the {num_tasks} tasks for {website_url}:"""

    for attempt in range(max_retries):
        try:
            response_text = llm.generate(prompt)
            tasks = response_text.strip().split('\n')
            
            # Filter out any empty lines from the response
            tasks = [task.strip() for task in tasks if task.strip()]
            
            # Remove numbering from the tasks (handles various numbering formats)
            import re
            cleaned_tasks = []
            for task in tasks:
                # Skip lines that are clearly headers, analysis, or markdown formatting
                if (task.startswith('#') or 
                    task.startswith('**') or 
                    task.startswith('*   **') or
                    task.lower().startswith('website') or
                    task.lower().startswith('analysis') or
                    task.lower().startswith('category:') or
                    task.lower().startswith('purpose:') or
                    'analysis:' in task.lower() or
                    len(task) < 20):  # Tasks should be reasonably detailed
                    continue
                
                # Remove patterns like "1.", "1)", "Task 1:", etc.
                cleaned_task = re.sub(r'^\d+[\.\)]\s*', '', task)
                cleaned_task = re.sub(r'^Task\s+\d+:\s*', '', cleaned_task, flags=re.IGNORECASE)
                cleaned_task = re.sub(r'^\*\s+', '', cleaned_task)  # Remove bullet points
                
                if cleaned_task and len(cleaned_task) >= 20:  # Ensure it's a substantial task
                    cleaned_tasks.append(cleaned_task)
            
            return cleaned_tasks
            
        except Exception as e:
            logger.error(f"Error generating tasks for {website_url} (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                logger.info(f"Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
                retry_delay *= 2  # Exponential backoff
            else:
                logger.error(f"Failed to generate tasks for {website_url} after {max_retries} attempts")
                return []


def get_processed_websites(output_csv_path: str) -> set:
    """
    Returns a set of websites that have already been processed.
    
    Args:
        output_csv_path: Path to the output CSV file
    
    Returns:
        Set of processed website URLs
    """
    processed = set()
    if os.path.exists(output_csv_path):
        try:
            with open(output_csv_path, 'r', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                for row in reader:
                    if 'Website' in row:
                        processed.add(row['Website'])
        except Exception as e:
            logger.warning(f"Could not read existing output file: {e}")
    return processed


def process_websites(
    input_csv_path: str,
    output_csv_path: str,
    llm: LLMProvider,
    num_tasks: int = 15,
    domain_col: str = 'Domain'
):
    """
    Process websites from input CSV and generate tasks.
    
    Args:
        input_csv_path: Path to input CSV file
        output_csv_path: Path to output CSV file
        llm: LLMProvider instance
        num_tasks: Number of tasks to generate per website
        domain_col: Name of the domain column in input CSV
    """
    if not os.path.exists(input_csv_path):
        logger.error(f"Input file not found: {input_csv_path}")
        return
    
    # Get already processed websites
    processed_websites = get_processed_websites(output_csv_path)
    logger.info(f"Found {len(processed_websites)} already processed websites")
    
    # Check if output file exists and has header
    file_exists = os.path.exists(output_csv_path)
    
    with open(input_csv_path, 'r', encoding='utf-8') as infile, \
         open(output_csv_path, 'a', newline='', encoding='utf-8') as outfile:
        
        reader = csv.DictReader(infile)
        writer = csv.writer(outfile)
        
        # Validate input columns
        if domain_col not in reader.fieldnames:
            logger.error(f"Column '{domain_col}' not found in input CSV. Available columns: {reader.fieldnames}")
            return
        
        # Write header only if file is new
        if not file_exists:
            writer.writerow(['Website', 'Task'])
        
        processed_count = 0
        skipped_count = 0
        
        for row in reader:
            domain = row[domain_col]
            website_url = f"http://{domain}" if not domain.startswith('http') else domain
            
            # Skip if already processed
            if website_url in processed_websites:
                logger.info(f"Skipping already processed website: {domain}")
                skipped_count += 1
                continue
            
            logger.info(f"Generating tasks for {domain}...")
            tasks = generate_tasks_for_website(llm, website_url, num_tasks)
            
            if tasks:
                for task in tasks:
                    writer.writerow([website_url, task])
                logger.info(f"Successfully generated {len(tasks)} tasks for {domain}")
                processed_count += 1
                outfile.flush()  # Flush after each website to ensure data is saved
            else:
                logger.warning(f"No tasks generated for {domain}")
        
        logger.info(f"\nProcessing complete!")
        logger.info(f"Newly processed websites: {processed_count}")
        logger.info(f"Skipped already processed websites: {skipped_count}")


def categorize_tasks(output_csv_path: str, model: str):
    """
    Automatically categorize generated tasks using task_categorization.py
    
    Args:
        output_csv_path: Path to the tasks CSV file
        model: Model name to use for categorization
    """
    try:
        import subprocess
        logger.info("Starting automatic task categorization...")
        
        # Run the task categorization script
        result = subprocess.run([
            'python', 'task_categorization.py',
            '--subcategory=true',
            '--login=true',
            '--tags=true',
            f'--input={output_csv_path}',
            f'--model={model}',
            '--task-col=Task',
            '--website-col=Website'
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info("Task categorization completed successfully!")
        else:
            logger.error(f"Task categorization failed: {result.stderr}")
    
    except Exception as e:
        logger.error(f"Error during categorization: {e}")
        logger.info("You can manually categorize tasks later using task_categorization.py")


def main():
    """Main function with command line argument parsing."""
    parser = argparse.ArgumentParser(
        description='Generate web browsing tasks for a list of websites using LLMs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate tasks using GPT-5
  python task_generation.py --input websites.csv --output tasks.csv --model gpt-5
  
  # Generate tasks using Claude
  python task_generation.py --input websites.csv --output tasks.csv --model claude-sonnet-4-5-20250929
  
  # Generate tasks using Gemini with auto-categorization
  python task_generation.py --input websites.csv --output tasks.csv --model gemini-2.5-pro --categorize

Required environment variables (in .env file):
  - OPENAI_API_KEY (for GPT models)
  - ANTHROPIC_API_KEY (for Claude models)
  - GEMINI_API_KEY (for Gemini models)
        """
    )
    
    parser.add_argument('--input', type=str, required=True,
                       help='Input CSV file with website list')
    parser.add_argument('--output', type=str, default='generated_tasks.csv',
                       help='Output CSV file for generated tasks (default: generated_tasks.csv)')
    parser.add_argument('--model', type=str, default='gpt-5',
                       help='LLM model to use (e.g., gpt-5, claude-sonnet-4-5-20250929, gemini-2.5-pro)')
    parser.add_argument('--tasks-per-site', type=int, default=15,
                       help='Number of tasks to generate per website (default: 15)')
    parser.add_argument('--categorize', action='store_true',
                       help='Automatically categorize generated tasks after generation')
    parser.add_argument('--domain-col', type=str, default='Domain',
                       help='Column name for domain in input CSV (default: Domain)')
    
    args = parser.parse_args()
    
    logger.info(f"Starting task generation with settings:")
    logger.info(f"  Input file: {args.input}")
    logger.info(f"  Output file: {args.output}")
    logger.info(f"  Model: {args.model}")
    logger.info(f"  Tasks per site: {args.tasks_per_site}")
    logger.info(f"  Auto-categorize: {args.categorize}")
    
    try:
        # Initialize LLM provider
        llm = LLMProvider(args.model)
        logger.info(f"Initialized {llm.provider} provider with model {args.model}")
        
        # Process websites
        process_websites(
            args.input,
            args.output,
            llm,
            args.tasks_per_site,
            args.domain_col
        )
        
        # Optionally categorize tasks
        if args.categorize:
            categorize_tasks(args.output, args.model)
        
    except KeyboardInterrupt:
        logger.info("\nProcess interrupted by user. Progress has been saved.")
    except Exception as e:
        logger.error(f"Error: {e}")
        raise


if __name__ == "__main__":
    main()

