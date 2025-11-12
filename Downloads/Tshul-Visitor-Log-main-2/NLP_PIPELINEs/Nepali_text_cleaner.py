#!/usr/bin/env python3
"""
Nepali Text Cleaner - Enhanced with Duplicate Detection
Tracks processed records and only processes new data
"""

import re
import unicodedata
import logging
import requests
import math
import json
from typing import List, Dict, Optional, Set
from pathlib import Path

from utils import ProcessingResult, ensure_directory, save_json_data, create_metadata_dict, generate_timestamp_filename

logger = logging.getLogger(__name__)


class NepaliTextCleaner:
    """Nepali text cleaning pipeline with encoding fix, segmentation, and duplicate detection."""

    TEXT_FIELDS = [
        'title', 'description', 'content', 'text', 'body',
        'Grievance', 'grievance', 'Grievence', 'grievence',
        'Grievence Type', 'grievence type', 'Grievance Type', 'grievance type',
        'complaint', 'Complaint', 'response',
        'message', 'Message', 'feedback', 'Feedback'
    ]

    def __init__(self, server_url: str = "", output_dir: str = "cleaned_data", config: Optional[Dict] = None):
        self.server_url = server_url
        self.output_dir = output_dir
        self.config = config or self._get_default_cleaning_config()
        
        # Duplicate tracking
        self.processed_ids_file = Path(self.output_dir) / "processed_ids.json"
        self.processed_ids: Set[str] = self._load_processed_ids()

        if not ensure_directory(self.output_dir):
            raise RuntimeError(f"Failed to create output directory: {self.output_dir}")

        self._initialize_components()

    def _get_default_cleaning_config(self) -> Dict:
        return {
            "preserve_numbers": True,
            "normalize_unicode": True,
            "remove_extra_whitespace": True,
            "standardize_punctuation": True,
            "remove_urls": True,
            "remove_emails": True,
            "normalize_devanagari_numerals": False,
            "remove_html_tags": True,
            "remove_excessive_punctuation": True,
            "preserve_sentence_structure": True,
            "min_text_length": 10,
            "max_text_length": 10000,
            "fix_encoding_issues": True,
            "enable_word_segmentation": True,
            "enable_duplicate_detection": True  # New config
        }

    def _initialize_components(self):
        self.devanagari_to_arabic = {
            '०': '0', '१': '1', '२': '2', '३': '3', '४': '4',
            '५': '5', '६': '6', '७': '7', '८': '8', '९': '9'
        }
        self._initialize_nepali_dictionary()
        self._compile_patterns()

    def _initialize_nepali_dictionary(self):
        self.nepali_words = {
            'छ', 'हो', 'हुन्छ', 'भयो', 'गर्छ', 'गर्नु', 'पर्छ', 'गर्न', 'लाग्छ',
            'पर्ने', 'भएको', 'गरेको', 'भएन', 'गर्ने', 'हुने', 'गरौं', 'पर्यो',
            'नेपाल', 'सरकार', 'जनता', 'मान्छे', 'काम', 'देश', 'समाज',
            'नागरिक', 'मुद्दा', 'प्रधानमन्त्री', 'राष्ट्रपति', 'संसद', 'कानून',
            'म', 'तिमी', 'उनी', 'यो', 'त्यो', 'हामी', 'तपाईं', 'उनीहरू',
            'मेरो', 'तिम्रो', 'उनको', 'हाम्रो', 'तपाईंको',
            'को', 'ले', 'लाई', 'मा', 'बाट', 'सँग', 'का', 'की', 'के',
            'किन', 'कि', 'र', 'वा', 'तर', 'न', 'नि', 'त', 'पनि',
            'राम्रो', 'नराम्रो', 'ठूलो', 'सानो', 'धेरै', 'थोरै',
            'भ्रष्टाचार', 'मुख्य', 'नियन्त्रण', 'उत्तरदायित्व',
            'लिनु', 'प्रणाली', 'कार्यालय', 'सेवा', 'शिक्षा'
        }

    def _compile_patterns(self):
        self.url_pattern = re.compile(r'http[s]?://[^\s]+')
        self.email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b')
        self.html_pattern = re.compile(r'<[^>]+>')
        self.whitespace_pattern = re.compile(r'[ \t]+')
        self.excessive_punct_pattern = re.compile(r'[^\w\s\u0900-\u097F]{3,}')
        self.number_patterns = [
            re.compile(r'[\d०-९]+\.?[\d०-९]*\s*%'),
            re.compile(r'(?:रु\.?|Rs\.?)\s*[\d०-९,]+\.?[\d०-९]*')
        ]

    # ---------------- Duplicate Detection ---------------- #

    def _load_processed_ids(self) -> Set[str]:
        """Load previously processed IDs from file"""
        if not self.processed_ids_file.exists():
            return set()
        
        try:
            with open(self.processed_ids_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return set(data.get('processed_ids', []))
        except Exception as e:
            logger.warning(f"Could not load processed IDs: {e}")
            return set()

    def _save_processed_ids(self):
        """Save processed IDs to file"""
        try:
            with open(self.processed_ids_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'processed_ids': list(self.processed_ids),
                    'last_updated': create_metadata_dict()['timestamp']
                }, f, ensure_ascii=False, indent=2)
            logger.info(f"Saved {len(self.processed_ids)} processed IDs")
        except Exception as e:
            logger.error(f"Failed to save processed IDs: {e}")

    def _filter_new_records(self, articles: List[Dict]) -> tuple[List[Dict], int]:
        """
        Filter out already processed records
        
        Returns:
            (new_articles, duplicate_count)
        """
        if not self.config.get("enable_duplicate_detection", True):
            return articles, 0

        new_articles = []
        duplicate_count = 0
        
        for article in articles:
            # Extract ID from various possible fields
            record_id = self._extract_record_id(article)
            
            if record_id and record_id in self.processed_ids:
                duplicate_count += 1
                continue
            
            new_articles.append(article)
        
        logger.info(f"Filtered: {len(new_articles)} new, {duplicate_count} duplicates")
        return new_articles, duplicate_count

    def _extract_record_id(self, article: Dict) -> Optional[str]:
        """Extract unique ID from article/grievance record"""
        # Try multiple ID field names
        id_fields = ['id', 'Id', 'ID', '_id', 'recordId', 'grievanceId', 'submissionNo', 'displaySubmissionNo']
        
        for field in id_fields:
            if field in article and article[field]:
                return str(article[field])
        
        return None

    def _mark_as_processed(self, articles: List[Dict]):
        """Mark articles as processed by storing their IDs"""
        for article in articles:
            record_id = self._extract_record_id(article)
            if record_id:
                self.processed_ids.add(record_id)
        
        self._save_processed_ids()

    # ---------------- Encoding + Unicode ---------------- #

    def fix_encoding_issues(self, text: str) -> str:
        if not self.config.get("fix_encoding_issues", True):
            return text
        text = text.replace("?", "")
        return unicodedata.normalize("NFC", text)

    # ---------------- Segmentation ---------------- #

    def segment_nepali_text(self, text: str) -> str:
        if not self.config.get("enable_word_segmentation", True):
            return text
        if not text or ' ' in text:
            return text
        result, i = [], 0
        while i < len(text):
            matched = False
            for length in range(min(20, len(text) - i), 0, -1):
                word = text[i:i + length]
                if word in self.nepali_words:
                    result.append(word)
                    i += length
                    matched = True
                    break
            if not matched:
                result.append(text[i])
                i += 1
        return ' '.join(result)

    # ---------------- Cleaning ---------------- #

    def normalize_unicode(self, text: str) -> str:
        return unicodedata.normalize('NFC', text).replace('\u200b', '').replace('\ufeff', '')

    def remove_html_tags(self, text: str) -> str:
        return self.html_pattern.sub(' ', text)

    def remove_urls(self, text: str) -> str:
        return self.url_pattern.sub(' ', text)

    def remove_emails(self, text: str) -> str:
        return self.email_pattern.sub(' ', text)

    def standardize_punctuation(self, text: str) -> str:
        if not text:
            return text
        text = text.replace('॥', '।')
        text = re.sub(r'([।.!?])\s*[।.!?]+', r'\1', text)
        text = re.sub(r'[^A-Za-z\u0900-\u097F\s.,!?।\'""''()-]', '', text)
        text = re.sub(r'([।,!?.]){2,}', r'\1', text)
        return text

    def normalize_whitespace(self, text: str) -> str:
        if not text:
            return text
        text = text.replace('\r', ' ').replace('\n', ' ')
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\s+([।,!?\.])', r'\1', text)
        text = re.sub(r'([।,!?\.])(\S)', r'\1 \2', text)
        text = re.sub(r' {2,}', ' ', text)
        return text.strip()

    def normalize_devanagari_numerals(self, text: str) -> str:
        for dev, ar in self.devanagari_to_arabic.items():
            text = text.replace(dev, ar)
        return text

    # ---------------- Main Cleaning ---------------- #

    def clean_text(self, text: str) -> Optional[str]:
        if not text or not text.strip():
            return None
        try:
            text = text.encode("latin1").decode("utf-8")
        except Exception:
            pass

        text = self.normalize_unicode(text)
        text = self.fix_encoding_issues(text)
        text = self.segment_nepali_text(text)
        text = self.remove_html_tags(text)
        text = self.remove_urls(text)
        text = self.remove_emails(text)
        text = self.standardize_punctuation(text)
        text = self.normalize_whitespace(text)
        text = self.normalize_devanagari_numerals(text)

        cleaned = text.strip()
        if len(cleaned) < self.config["min_text_length"]:
            return None
        return cleaned

    # ---------------- Live Data Processing ---------------- #
    
    def process_live_data(self, endpoint: str) -> ProcessingResult:
        """
        Fetch and process data from API endpoint with duplicate detection
        """
        result = ProcessingResult()
        
        try:
            # Construct full URL
            url = f"{self.server_url}{endpoint}"
            logger.info(f"Fetching data from: {url}")
            
            # Fetch data from API
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            raw_data = response.json()
            logger.info(f"Successfully fetched data from API")
            
            # Extract articles from response
            all_articles = self._extract_articles_from_response(raw_data)
            
            if not all_articles:
                result.error = "No articles found in API response"
                return result
            
            total_fetched = len(all_articles)
            logger.info(f"Extracted {total_fetched} total articles from API")
            
            # Filter for new records only
            new_articles, duplicate_count = self._filter_new_records(all_articles)
            
            if not new_articles:
                logger.info("No new articles to process")
                result.success = True
                result.data = {
                    "articles_fetched": total_fetched,
                    "new_articles": 0,
                    "duplicate_articles": duplicate_count,
                    "articles_cleaned": 0,
                    "retention_rate": 0.0,
                    "filepath": None
                }
                return result
            
            logger.info(f"Processing {len(new_articles)} new articles")
            
            # Process new articles
            process_result = self.process_articles(new_articles)
            
            if not process_result.success:
                result.error = process_result.error
                return result
            
            # Mark as processed
            self._mark_as_processed(new_articles)
            
            # Save cleaned data
            filename = generate_timestamp_filename("cleaned_articles")
            save_result = self.save_cleaned_data(process_result.data, filename)
            
            if not save_result.success:
                result.error = save_result.error
                return result
            
            # Return success with statistics
            result.success = True
            result.data = {
                "articles_fetched": total_fetched,
                "new_articles": len(new_articles),
                "duplicate_articles": duplicate_count,
                "articles_cleaned": process_result.data['cleaned_count'],
                "retention_rate": process_result.data['retention_rate'],
                "filepath": save_result.data['filepath']
            }
            
            logger.info(f"Successfully processed {result.data['articles_cleaned']} new articles")
            
        except requests.exceptions.RequestException as e:
            result.error = f"Failed to fetch data from API: {e}"
            logger.error(result.error)
        except Exception as e:
            result.error = f"Error processing live data: {e}"
            logger.error(result.error, exc_info=True)
        
        return result

    def _extract_articles_from_response(self, raw_data: dict) -> list:
        """Extract articles from API response with flexible structure handling"""
        try:
            if isinstance(raw_data, list):
                return raw_data
            
            for key in ['articles', 'data', 'items', 'content', 'posts', 'records', 'grievances']:
                if key in raw_data and isinstance(raw_data[key], list):
                    return raw_data[key]
            
            if self._looks_like_article_data(raw_data):
                return [raw_data]
            
            articles = []
            for key, value in raw_data.items():
                if isinstance(value, dict) and self._looks_like_article_data(value):
                    articles.append(value)
            
            return articles
            
        except Exception as e:
            logger.error(f"Error extracting articles from response: {e}")
            return []

    def _looks_like_article_data(self, item: dict) -> bool:
        """Check if a dictionary looks like an article or grievance record"""
        if not isinstance(item, dict):
            return False
        
        text_fields = [
            'title', 'content', 'description', 'text', 'body',
            'Grievance', 'grievance', 'complaint', 'Complaint',
            'message', 'Message', 'feedback', 'Feedback', 'response'
        ]
        
        has_text_field = any(
            field in item and isinstance(item[field], str) and item[field].strip()
            for field in text_fields
        )
        
        return has_text_field

    # ---------------- Article Processing ---------------- #

    def _sanitize_value(self, value):
        if value in [None, "", "nan", "NaN", "null", "None"]:
            return None
        try:
            if isinstance(value, float) and math.isnan(value):
                return None
        except Exception:
            pass
        return value

    
    def _extract_metadata_fields(self, article: Dict) -> Dict:
            metadata = {}

            # Fields to copy directly
            fields_to_copy = [
                'id', 'fullName', 'gender','ageGroup','location',
                'province', 'provinceId', 'responseType', 'district', 'concernType',
            ]

            # Copy the normal fields
            for field in fields_to_copy:
                if field in article:
                    val = self._sanitize_value(article[field])
                    if val is not None:
                        metadata[field.lower()] = val

            # # ConcernType separately
            # concern_type = article.get("concernType", {})
            # if concern_type:
            #     name = concern_type.get("name")
            #     name_np = concern_type.get("nameNp")
            #     if name:
            #         metadata["concerntypename"] = self._sanitize_value(name)
            #     if name_np:
            #         metadata["concerntypenamenp"] = self._sanitize_value(name_np)


            #     # AgeGroup separately
            # age_group = article.get("ageGroup", {})
            # if age_group:
            #     name = age_group.get("name")
            #     if name:
            #         metadata["agegroup"] = self._sanitize_value(name)

            return metadata

    def process_articles(self, articles: List[Dict]) -> ProcessingResult:
        result = ProcessingResult()
        try:
            cleaned_articles = []
            original_count = len(articles)
            cleaned_count = 0

            for i, art in enumerate(articles, 1):
                parts = [art.get(f, "") for f in self.TEXT_FIELDS if isinstance(art.get(f), str)]
                combined = " ".join(p for p in parts if p)
                if not combined:
                    continue
                clean_txt = self.clean_text(combined)
                if not clean_txt:
                    continue
                meta = self._extract_metadata_fields(art)
                cleaned_articles.append({
                    "original_id": art.get("id", f"record_{i}"),
                    "cleaned_content": clean_txt,
                    "metadata": meta
                })
                cleaned_count += 1

            retention = (cleaned_count / original_count * 100) if original_count > 0 else 0
            result.success = True
            result.data = {
                "articles": cleaned_articles,
                "original_count": original_count,
                "cleaned_count": cleaned_count,
                "retention_rate": retention
            }

        except Exception as e:
            result.error = f"Error processing articles: {e}"
            logger.error(result.error, exc_info=True)
        return result

    def save_cleaned_data(self, processed_data: Dict, filename: Optional[str] = None) -> ProcessingResult:
        result = ProcessingResult()
        try:
            filename = filename or generate_timestamp_filename("cleaned_articles")
            filepath = Path(self.output_dir) / filename
            metadata = create_metadata_dict(
                cleaning_config=self.config,
                total_articles=processed_data.get("cleaned_count", 0),
                retention_rate=processed_data.get("retention_rate", 0),
                articles=processed_data.get("articles", [])
            )
            if save_json_data(metadata, str(filepath)):
                result.success = True
                result.data = {"filepath": str(filepath)}
            else:
                result.error = "Failed to save cleaned data."
        except Exception as e:
            result.error = str(e)
        return result