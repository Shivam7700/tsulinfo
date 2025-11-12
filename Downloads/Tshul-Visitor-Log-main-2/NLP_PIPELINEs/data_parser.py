#!/usr/bin/env python3
"""
Data Parsers - Unified data loading and parsing module
Handles API responses and local files (JSON, CSV, Excel)
"""

import pandas as pd
import json
import requests
import io
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)


def parse_data_source(source: str, is_url: bool = True, expected_format: Optional[str] = None) -> Union[List[Dict], Dict]:
    """
    Load and parse data from a URL or local file.
    Supports JSON, CSV, and Excel formats.
    
    Args:
        source: URL or file path to the data source
        is_url: True if source is a URL, False if it's a local file path
        expected_format: Expected format ('json', 'csv', 'excel'). If None, auto-detect.
    
    Returns:
        Parsed data as list of dictionaries or dictionary
    
    Raises:
        ValueError: If format is unsupported or cannot be detected
        FileNotFoundError: If local file doesn't exist
        requests.RequestException: If URL fetch fails
    """
    if is_url:
        return _parse_from_url(source, expected_format)
    else:
        return _parse_from_file(source, expected_format)


def _parse_from_url(url: str, expected_format: Optional[str] = None) -> Union[List[Dict], Dict]:
    """Parse data from URL (API endpoint)"""
    try:
        logger.info(f"Fetching data from URL: {url}")
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        content_type = response.headers.get("Content-Type", "")
        
        # Determine format
        fmt = expected_format or detect_format_from_content_type(content_type, url)
        logger.info(f"Detected format: {fmt}")
        
        if fmt == "json":
            data = response.json()
        elif fmt == "csv":
            df = pd.read_csv(io.StringIO(response.text))
            data = df.to_dict(orient="records")
        elif fmt == "excel":
            df = pd.read_excel(io.BytesIO(response.content))
            data = df.to_dict(orient="records")
        else:
            raise ValueError(f"Unsupported format: {fmt}")
        
        logger.info(f"Successfully parsed data from URL (format: {fmt})")
        return data
        
    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to fetch data from URL: {e}")
        raise
    except Exception as e:
        logger.error(f"Error parsing data from URL: {e}")
        raise


def _parse_from_file(filepath: str, expected_format: Optional[str] = None) -> Union[List[Dict], Dict]:
    """Parse data from local file"""
    try:
        path = Path(filepath)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        
        logger.info(f"Loading data from file: {filepath}")
        
        # Determine format
        fmt = expected_format or path.suffix.lower().strip(".")
        logger.info(f"Detected format: {fmt}")
        
        if fmt == "json":
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        elif fmt == "csv":
            df = pd.read_csv(path)
            data = df.to_dict(orient="records")
        elif fmt in ["xls", "xlsx"]:
            df = pd.read_excel(path)
            data = df.to_dict(orient="records")
        else:
            raise ValueError(f"Unsupported file format: {fmt}")
        
        logger.info(f"Successfully parsed data from file (format: {fmt})")
        return data
        
    except FileNotFoundError:
        logger.error(f"File not found: {filepath}")
        raise
    except Exception as e:
        logger.error(f"Error parsing data from file: {e}")
        raise


def detect_format_from_content_type(content_type: str, url: str) -> str:
    """
    Detect data format from content type header or URL extension
    
    Args:
        content_type: Content-Type header from HTTP response
        url: URL string
    
    Returns:
        Format string: 'json', 'csv', or 'excel'
    
    Raises:
        ValueError: If format cannot be detected
    """
    content_type = content_type.lower()
    url_lower = url.lower()
    
    # Check content type first
    if "application/json" in content_type:
        return "json"
    elif "text/csv" in content_type or "application/csv" in content_type:
        return "csv"
    elif "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" in content_type:
        return "excel"
    elif "application/vnd.ms-excel" in content_type:
        return "excel"
    
    # Fallback to URL extension
    if url_lower.endswith(".json"):
        return "json"
    elif url_lower.endswith(".csv"):
        return "csv"
    elif url_lower.endswith((".xlsx", ".xls")):
        return "excel"
    
    # Default to JSON for API endpoints without clear extension
    if "/api" in url_lower or "?" in url_lower:
        logger.warning("Could not detect format from content-type or URL, defaulting to JSON")
        return "json"
    
    raise ValueError(f"Could not detect content type format from: {content_type} and URL: {url}")


def validate_data_structure(data: Any) -> bool:
    """
    Validate that parsed data has expected structure
    
    Args:
        data: Parsed data to validate
    
    Returns:
        True if data structure is valid, False otherwise
    """
    if data is None:
        return False
    
    # Accept list of dictionaries
    if isinstance(data, list):
        if not data:  # Empty list
            return False
        return all(isinstance(item, dict) for item in data)
    
    # Accept dictionary (single item or wrapped data)
    if isinstance(data, dict):
        return True
    
    return False