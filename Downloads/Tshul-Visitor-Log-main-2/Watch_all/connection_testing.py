"""
AUTOMATIC NLP PIPELINE WITH AUTO-UPDATING CUMULATIVE VISUALIZATIONS + AUTO-SAVE
Processes files → Updates cumulative visualizations automatically → Saves results → User reviews
✓ AUTOMATIC SAVING to local files (CSV + Visualizations only)
✓ Individual file results saved as CSV + Visualization data
✓ Cumulative results saved and updated continuously
✓ NO JSON summaries/metadata - Just CSV + Charts

ENHANCED FEATURES:
✓ Processes existing files on startup (initial backlog)
✓ Watches for new files (ongoing automation)
✓ Prevents duplicate processing with tracking
✓ AUTO-UPDATES cumulative visualizations as new files arrive
✓ AUTO-SAVES CSV + Visualizations only
✓ 18+ professional charts showing ALL data combined
✓ Individual file results + Master cumulative view
"""

import time
import json
import logging
import pandas as pd
from pathlib import Path
from datetime import datetime
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from flask import Flask, render_template, request, jsonify, send_file
import threading
import webbrowser

import sys
import os

# Add Project G folder to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Import your NLP models
from Training_pipeline.nlp_models import SentimentAnalyzer, FastMultilingualClassifier, NamedEntityRecognizer, GPUUtil

# Import enhanced visualizations
from Training_pipeline.visualizations import generate_all_visualizations

# Configuration
CLEANED_DATA_FOLDER = Path(r"D:\.A Internship Documents\Project G\NLP_PIPELINEs\cleaned_data")
PROCESSED_FOLDER = CLEANED_DATA_FOLDER / "processed_preview"
RESULTS_FOLDER = Path(r"D:\.A Internship Documents\Project G\NLP_PIPELINEs\preview_results")

# NEW: Auto-save configuration
AUTOSAVE_FOLDER = RESULTS_FOLDER / "autosave"
INDIVIDUAL_RESULTS_FOLDER = AUTOSAVE_FOLDER / "individual_files"
CUMULATIVE_RESULTS_FOLDER = AUTOSAVE_FOLDER / "cumulative"
VISUALIZATIONS_FOLDER = AUTOSAVE_FOLDER / "visualizations"

CHECK_INTERVAL = 10

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Ensure folders exist
for folder in [PROCESSED_FOLDER, RESULTS_FOLDER, AUTOSAVE_FOLDER, 
               INDIVIDUAL_RESULTS_FOLDER, CUMULATIVE_RESULTS_FOLDER,
               VISUALIZATIONS_FOLDER]:
    folder.mkdir(parents=True, exist_ok=True)

# Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'nlp-preview-system'

# Global storage for processed results and tracking
processed_results = {}
processed_files_tracker = set()  # Track processed files to prevent duplicates

# Cumulative data storage
cumulative_data = {
    'dataframes': [],  # List of all processed dataframes
    'combined_df': None,  # Combined dataframe
    'visualizations': {},  # Cumulative visualizations
    'file_count': 0,
    'last_updated': None,
    'processed_files': []  # List of filenames
}


class AutoSaveManager:
    """Manages automatic saving of CSV and Visualizations only"""
    
    @staticmethod
    def save_individual_result(result_id: str, result_data: dict):
        """
        Save individual file processing results (CSV + Visualizations only)
        
        Args:
            result_id: Unique identifier for the result
            result_data: Dictionary containing dataframe, metadata, etc.
        """
        try:
            df = result_data['dataframe']
            source_file = result_data['source_file']
            
            # Create folder for this file
            file_folder = INDIVIDUAL_RESULTS_FOLDER / f"{source_file.replace('.json', '')}_{result_id}"
            file_folder.mkdir(parents=True, exist_ok=True)
            
            # 1. Save CSV
            csv_path = file_folder / f"{source_file.replace('.json', '')}_results.csv"
            df.to_csv(csv_path, index=False, encoding='utf-8')
            logger.info(f"💾 Saved CSV: {csv_path.name}")
            
            # 2. Save visualization data
            if 'visualizations' in result_data and result_data['visualizations']:
                viz_folder = file_folder / "visualizations"
                viz_folder.mkdir(exist_ok=True)
                
                viz_data_path = viz_folder / "visualization_data.json"
                with open(viz_data_path, 'w', encoding='utf-8') as f:
                    json.dump(result_data['visualizations'], f, ensure_ascii=False, indent=2)
                logger.info(f"💾 Saved visualization data: {viz_data_path.name}")
            
            logger.info(f"✅ Individual result saved: {file_folder.name}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error saving individual result: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False
    
    @staticmethod
    def save_cumulative_results():
        """Save cumulative results (CSV + Visualizations only)"""
        try:
            if cumulative_data['combined_df'] is None:
                logger.warning("⚠️ No cumulative data to save")
                return False
            
            df = cumulative_data['combined_df']
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # 1. Save cumulative CSV
            csv_path = CUMULATIVE_RESULTS_FOLDER / f"cumulative_results_{timestamp}.csv"
            df.to_csv(csv_path, index=False, encoding='utf-8')
            logger.info(f"💾 Saved cumulative CSV: {csv_path.name}")
            
            # 2. Save cumulative visualization data
            if cumulative_data['visualizations']:
                viz_path = CUMULATIVE_RESULTS_FOLDER / f"cumulative_visualizations_{timestamp}.json"
                with open(viz_path, 'w', encoding='utf-8') as f:
                    json.dump(cumulative_data['visualizations'], f, ensure_ascii=False, indent=2)
                logger.info(f"💾 Saved cumulative visualization data: {viz_path.name}")
            
            # 3. Save "latest" CSV version (overwrite)
            latest_csv = CUMULATIVE_RESULTS_FOLDER / "latest_cumulative_results.csv"
            df.to_csv(latest_csv, index=False, encoding='utf-8')
            logger.info(f"💾 Updated latest cumulative CSV")
            
            logger.info(f"✅ Cumulative results saved to: {CUMULATIVE_RESULTS_FOLDER}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error saving cumulative results: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False


class NLPProcessor:
    """NLP processing with cumulative visualization generation and auto-save"""
    
    def __init__(self):
        logger.info("🚀 Initializing NLP models...")
        gpu_info = GPUUtil.get_gpu_info()
        if gpu_info["available"]:
            logger.info(f"✓ GPU: {gpu_info['device_name']}")
        else:
            logger.warning("⚠ Running on CPU")
        
        self.sentiment_analyzer = SentimentAnalyzer()
        self.classifier = FastMultilingualClassifier()
        self.ner = NamedEntityRecognizer()
        self.autosave = AutoSaveManager()
        logger.info("✓ Models ready\n")
    
    def update_cumulative_visualizations(self):
        """Update cumulative visualizations with all processed data"""
        global cumulative_data
        
        if not cumulative_data['dataframes']:
            logger.warning("⚠️ No data to generate cumulative visualizations")
            return
        
        try:
            logger.info("📊 Updating cumulative visualizations...")
            
            # Combine all dataframes
            combined_df = pd.concat(cumulative_data['dataframes'], ignore_index=True)
            cumulative_data['combined_df'] = combined_df
            
            # Generate visualizations from combined data
            visualizations = generate_all_visualizations(combined_df)
            cumulative_data['visualizations'] = visualizations
            cumulative_data['last_updated'] = datetime.now().isoformat()
            
            logger.info(f"✓ Cumulative visualizations updated! Total records: {len(combined_df)}")
            logger.info(f"   Files included: {cumulative_data['file_count']}")
            logger.info(f"   Charts generated: {len(visualizations)}")
            
            # Auto-save cumulative results after update
            logger.info("💾 Auto-saving cumulative results...")
            self.autosave.save_cumulative_results()
            
        except Exception as e:
            logger.error(f"❌ Error updating cumulative visualizations: {e}")
            import traceback
            logger.error(traceback.format_exc())
    
    def process_file(self, file_path: Path, is_startup: bool = False):
        """
        Process file, update cumulative visualizations, and auto-save
        
        Args:
            file_path: Path to the JSON file
            is_startup: True if processing during startup scan, False for new files
        """
        global cumulative_data
        
        try:
            # Check if already processed to prevent duplicates
            file_key = str(file_path.absolute())
            if file_key in processed_files_tracker:
                logger.info(f"⏭️ Skipping already processed: {file_path.name}")
                return
            
            logger.info("="*70)
            prefix = "📄 STARTUP PROCESSING" if is_startup else "⚙ NEW FILE PROCESSING"
            logger.info(f"{prefix}: {file_path.name}")
            logger.info("="*70)
            
            # Load data
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Handle nested structure properly
            if 'articles' in data:
                articles = data['articles']
            else:
                articles = data if isinstance(data, list) else [data]
        
            # Flatten the nested structure
            records = []
            for article in articles:
                flat_record = {
                    # For classifier & sentiment
                    'cleaned_content': article.get('cleaned_content', ''),
                    
                    # For NER & visualizations - extract from metadata
                    'fullname': article.get('metadata', {}).get('fullname', ''),
                    'location': article.get('metadata', {}).get('location', ''),
                    'province': article.get('metadata', {}).get('province', ''),
                    'district': article.get('metadata', {}).get('district', ''),
                    'concerntype': article.get('metadata', {}).get('concerntype', 'Unknown'),
                    
                    # Other metadata for visualizations
                    'gender': article.get('metadata', {}).get('gender', ''),
                    'agegroup': article.get('metadata', {}).get('agegroup', ''),
                    'id': article.get('metadata', {}).get('id', ''),
                    
                    # Track source file
                    'source_file': file_path.name
                }
                records.append(flat_record)
            
            df = pd.DataFrame(records)
            logger.info(f"📊 Loaded {len(df)} records")
            
            # Validate that this is a proper data file
            if 'cleaned_content' not in df.columns:
                logger.warning(f"⚠️ Skipping {file_path.name} - Missing 'cleaned_content' column")
                logger.info("="*70 + "\n")
                processed_files_tracker.add(file_key)
                return
            
            # Check if we have actual content to process
            valid_content = df['cleaned_content'].dropna().astype(str)
            if len(valid_content) == 0:
                logger.warning(f"⚠️ Skipping {file_path.name} - No valid content found")
                logger.info("="*70 + "\n")
                processed_files_tracker.add(file_key)
                return
            
            categories = [
                "भ्रष्टाचार (Corruption)",
                "पूर्वाधार (Infrastructure)",
                "सार्वजनिक सेवा (Public Services)",
                "राजनीतिक मुद्दाहरू (Political Issues)",
                "कानून व्यवस्था (Law and Order)",
                "स्वास्थ्य सेवा (Healthcare)",
                "शिक्षा (Education)",
                "वातावरण (Environment)",
                "यातायात (Transportation)",
                "मानव अधिकार (Human Rights)"
            ]
            
            texts = df['cleaned_content'].dropna().astype(str).tolist()
            
            def truncate_text(texts, max_length=512):
                """Truncate texts to max token length for models"""
                truncated = []
                max_chars = max_length * 4
                for text in texts:
                    if len(text) > max_chars:
                        truncated.append(text[:max_chars])
                    else:
                        truncated.append(text)
                return truncated
            
            # Truncate all texts before processing
            texts = truncate_text(texts) 
            logger.info(f"📝 Truncated {len(texts)} texts to fit model limits")

            # Run NLP processing
            logger.info("💭 Running sentiment analysis...")
            sentiment_results = self.sentiment_analyzer.analyze_batch(texts)
            for i, result in enumerate(sentiment_results):
                df.at[i, 'sentiment_category'] = result['category']
                df.at[i, 'sentiment_confidence'] = result['confidence']
                df.at[i, 'sentiment_stars'] = result['stars']
            
            logger.info("🏷️ Running classification...")
            classification_results = self.classifier.classify_batch(texts, categories)
            for i, result in enumerate(classification_results):
                df.at[i, 'top_category'] = result['top_category']
                df.at[i, 'category_confidence'] = result['top_score']
                df.at[i, 'all_categories'] = ', '.join([f"{label} ({score:.2f})" 
                                                        for label, score in 
                                                        zip(result['labels'][:3], result['scores'][:3])])
            
            logger.info("👤 Running NER...")
            ner_results = self.ner.extract_batch(texts)
            for i, entities in enumerate(ner_results):
                df.at[i, 'entities'] = ", ".join([e['text'] for e in entities])
                df.at[i, 'entity_count'] = len(entities)
            
            logger.info("✓ Processing complete!")
            
            # Generate individual file visualizations
            logger.info("📊 Generating individual file visualizations...")
            visualizations = generate_all_visualizations(df)
            logger.info(f"✓ Generated {len(visualizations)} visualizations")
            
            # Store individual file results
            result_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            processed_results[result_id] = {
                'dataframe': df,
                'source_file': file_path.name,
                'original_path': str(file_path),
                'processed_time': datetime.now().isoformat(),
                'visualizations': visualizations,
                'is_startup': is_startup
            }
            
            # Auto-save individual file results
            logger.info("💾 Auto-saving individual file results...")
            self.autosave.save_individual_result(result_id, processed_results[result_id])
            
            # Add to cumulative data and update cumulative visualizations
            cumulative_data['dataframes'].append(df.copy())
            cumulative_data['file_count'] += 1
            cumulative_data['processed_files'].append(file_path.name)
            
            # Mark file as processed
            processed_files_tracker.add(file_key)
            
            logger.info(f"✓ Individual results ready: {result_id}")
            logger.info(f"🌐 View individual: http://localhost:5000/results/{result_id}")
            
            # Update cumulative visualizations (this will also auto-save)
            self.update_cumulative_visualizations()
            logger.info(f"🌐 View cumulative: http://localhost:5000/cumulative")
            
            logger.info("="*70 + "\n")
            
        except Exception as e:
            logger.error(f"❌ Error processing {file_path.name}: {e}")
            import traceback
            logger.error(traceback.format_exc())
    
    def process_existing_files(self, folder: Path):
        """Process all existing JSON files in the folder on startup"""
        # Get all JSON files
        all_json_files = list(folder.glob("*.json"))
        
        # Filter out common metadata/tracking files
        metadata_patterns = ['processed_ids', 'tracking', 'metadata', 'config', 'settings']
        json_files = [
            f for f in all_json_files 
            if not any(pattern in f.stem.lower() for pattern in metadata_patterns)
        ]
        
        skipped_files = len(all_json_files) - len(json_files)
        if skipped_files > 0:
            logger.info(f"ℹ️ Skipped {skipped_files} metadata/tracking file(s)")
        
        if not json_files:
            logger.info("🔭 No data files found in folder")
            return
        
        logger.info("\n" + "="*70)
        logger.info(f"🔍 INITIAL SCAN: Found {len(json_files)} data file(s) to process")
        logger.info("="*70)
        
        for idx, file_path in enumerate(json_files, 1):
            logger.info(f"\n[{idx}/{len(json_files)}] Processing existing file...")
            self.process_file(file_path, is_startup=True)
            
            # Small delay between files
            if idx < len(json_files):
                time.sleep(1)
        
        logger.info("\n" + "="*70)
        logger.info(f"✅ STARTUP PROCESSING COMPLETE: {len(json_files)} file(s) processed")
        logger.info(f"💾 All results auto-saved to: {AUTOSAVE_FOLDER}")
        logger.info("="*70)
        logger.info("👀 Now watching for new files...\n")


class FileHandler(FileSystemEventHandler):
    """File watcher for new files"""
    
    def __init__(self, processor: NLPProcessor):
        self.processor = processor
    
    def on_created(self, event):
        if event.is_directory:
            return
        
        file_path = Path(event.src_path)
        if file_path.suffix.lower() == ".json":
            time.sleep(2)  # Wait for file to be fully written
            self.processor.process_file(file_path, is_startup=False)


# ==================== FLASK WEB UI ====================

@app.route('/')
def home():
    """Home page showing cumulative stats and all processed results"""
    cumulative_stats = None
    if cumulative_data['combined_df'] is not None:
        df = cumulative_data['combined_df']
        cumulative_stats = {
            'total_records': len(df),
            'file_count': cumulative_data['file_count'],
            'last_updated': cumulative_data['last_updated'],
            'processed_files': cumulative_data['processed_files'],
            'autosave_folder': str(AUTOSAVE_FOLDER)
        }
    
    return render_template(
        'home.html',
        processed_results=processed_results,
        cumulative_stats=cumulative_stats
    )


@app.route('/cumulative')
def cumulative():
    """View cumulative results with all data combined"""
    if cumulative_data['combined_df'] is None:
        return "No data processed yet", 404
    
    df = cumulative_data['combined_df']
    
    sentiment_counts = df['sentiment_category'].value_counts().to_dict() if 'sentiment_category' in df.columns else {}
    avg_stars = df['sentiment_stars'].mean() if 'sentiment_stars' in df.columns else 0
    avg_confidence = df['sentiment_confidence'].mean() if 'sentiment_confidence' in df.columns else 0
    
    return render_template(
        'cumulative.html',
        total_records=len(df),
        file_count=cumulative_data['file_count'],
        processed_files=cumulative_data['processed_files'],
        last_updated=cumulative_data['last_updated'],
        sentiment_counts=sentiment_counts,
        avg_stars=avg_stars,
        avg_confidence=avg_confidence,
        visualizations=cumulative_data['visualizations'],
        autosave_folder=str(AUTOSAVE_FOLDER)
    )


@app.route('/results/<result_id>')
def results(result_id):
    """View individual file results with visualizations"""
    if result_id not in processed_results:
        return "Result not found", 404
    
    result = processed_results[result_id]
    df = result['dataframe']
    
    sentiment_counts = df['sentiment_category'].value_counts().to_dict() if 'sentiment_category' in df.columns else {}
    avg_stars = df['sentiment_stars'].mean() if 'sentiment_stars' in df.columns else 0
    avg_confidence = df['sentiment_confidence'].mean() if 'sentiment_confidence' in df.columns else 0
    
    return render_template(
        'results.html',
        result_id=result_id,
        source_file=result['source_file'],
        total_records=len(df),
        sentiment_counts=sentiment_counts,
        avg_stars=avg_stars,
        avg_confidence=avg_confidence,
        visualizations=result['visualizations']
    )


@app.route('/data_table/<result_id>')
def data_table(result_id):
    """View data in table format"""
    if result_id not in processed_results:
        return "Result not found", 404
    
    result = processed_results[result_id]
    df = result['dataframe']
    
    return render_template(
        'data_table.html',
        result_id=result_id,
        source_file=result['source_file'],
        total_records=len(df),
        data=df
    )


@app.route('/cumulative_table')
def cumulative_table():
    """View cumulative data in table format"""
    if cumulative_data['combined_df'] is None:
        return "No data processed yet", 404
    
    df = cumulative_data['combined_df']
    
    return render_template(
        'cumulative_table.html',
        total_records=len(df),
        file_count=cumulative_data['file_count'],
        data=df
    )


@app.route('/download_csv/<result_id>')
def download_csv(result_id):
    """Download individual CSV file"""
    if result_id not in processed_results:
        return "Result not found", 404
    
    result = processed_results[result_id]
    df = result['dataframe']
    
    csv_filename = f"nlp_results_{result['source_file'].replace('.json', '')}_{result_id}.csv"
    csv_path = RESULTS_FOLDER / csv_filename
    df.to_csv(csv_path, index=False, encoding='utf-8')
    
    return send_file(csv_path, as_attachment=True, download_name=csv_filename)


@app.route('/download_cumulative_csv')
def download_cumulative_csv():
    """Download cumulative CSV file"""
    if cumulative_data['combined_df'] is None:
        return "No data processed yet", 404
    
    df = cumulative_data['combined_df']
    
    csv_filename = f"cumulative_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    csv_path = RESULTS_FOLDER / csv_filename
    df.to_csv(csv_path, index=False, encoding='utf-8')
    
    return send_file(csv_path, as_attachment=True, download_name=csv_filename)


def run_flask():
    """Run Flask app"""
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)


def main():
    """Main execution"""
    print("\n" + "="*70)
    print("🚀 AUTO-UPDATING CUMULATIVE NLP PREVIEW SYSTEM + AUTO-SAVE")
    print("   ✓ 18+ Professional Visualizations")
    print("   ✓ AUTO-UPDATES cumulative visualizations on new files")
    print("   ✓ AUTO-SAVES CSV + Visualizations only")
    print("   ✓ Processes existing files on startup")
    print("   ✓ Watches for new files automatically")
    print("   ✓ Beautiful UI with Interactive Charts")
    print("   ✓ Individual file results + Master cumulative view")
    print("="*70 + "\n")
    
    logger.info(f"💾 Auto-save location: {AUTOSAVE_FOLDER}")
    logger.info(f"   📁 Individual files: {INDIVIDUAL_RESULTS_FOLDER}")
    logger.info(f"   📁 Cumulative results: {CUMULATIVE_RESULTS_FOLDER}")
    logger.info(f"   📁 Visualizations: {VISUALIZATIONS_FOLDER}\n")
    
    # Start Flask in separate thread
    flask_thread = threading.Thread(target=run_flask, daemon=True)
    flask_thread.start()
    
    # Wait for Flask to start
    time.sleep(2)
    
    # Open browser
    webbrowser.open('http://localhost:5000')
    
    logger.info("🌐 Web UI started at http://localhost:5000")
    logger.info(f"👁️ Watching: {CLEANED_DATA_FOLDER}")
    logger.info(f"💾 Manual CSV exports: {RESULTS_FOLDER}\n")
    
    # Initialize NLP processor
    processor = NLPProcessor()
    
    # STEP 1: Process all existing files on startup
    logger.info("🔍 STEP 1: Scanning for existing files...")
    processor.process_existing_files(CLEANED_DATA_FOLDER)
    
    # STEP 2: Start watching for new files
    logger.info("\n🔍 STEP 2: Starting file watcher for new files...")
    event_handler = FileHandler(processor)
    observer = Observer()
    observer.schedule(event_handler, str(CLEANED_DATA_FOLDER), recursive=False)
    observer.start()
    
    logger.info("✅ System ready! Watching for new files...\n")
    logger.info("🌐 Access cumulative view: http://localhost:5000/cumulative\n")
    logger.info("💾 All results are automatically saved!\n")
    
    try:
        while True:
            time.sleep(CHECK_INTERVAL)
    except KeyboardInterrupt:
        logger.info("\n🛑 Stopping...")
        observer.stop()
    observer.join()
    logger.info("✅ Shutdown complete\n")


if __name__ == "__main__":
    main()