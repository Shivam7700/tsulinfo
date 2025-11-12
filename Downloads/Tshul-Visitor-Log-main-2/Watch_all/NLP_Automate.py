"""
FULLY AUTOMATIC NLP PROCESSING PIPELINE WITH VISUALIZATIONS
Processes files → Analyzes with NLP → Stores in DB → Generates visualizations → Creates HTML reports
"""

import time
import json
import logging
import sqlite3
import pandas as pd
from pathlib import Path
from datetime import datetime
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# Import your NLP models and visualizations
from Training_pipeline.nlp_models import SentimentAnalyzer, FastMultilingualClassifier, NamedEntityRecognizer, GPUUtil
from Training_pipeline.visualizations import GrievanceVisualizer

# Configuration
CLEANED_DATA_FOLDER = Path(r"D:\.A Internship Documents\Project G\NLP_PIPELINEs\cleaned_data")
PROCESSED_FOLDER = CLEANED_DATA_FOLDER / "processed"
RESULTS_FOLDER = Path(r"D:\.A Internship Documents\Project G\NLP_PIPELINEs\nlp_results")
VISUALIZATIONS_FOLDER = RESULTS_FOLDER / "visualizations"
REPORTS_FOLDER = RESULTS_FOLDER / "reports"
DB_PATH = RESULTS_FOLDER / "nlp_database.db"
CHECK_INTERVAL = 10  # seconds

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(RESULTS_FOLDER / "pipeline.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Ensure all folders exist
for folder in [PROCESSED_FOLDER, RESULTS_FOLDER, VISUALIZATIONS_FOLDER, REPORTS_FOLDER]:
    folder.mkdir(parents=True, exist_ok=True)


class DatabaseManager:
    """Manages SQLite database for storing NLP results"""
    
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Create comprehensive tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Main results table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS nlp_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                original_id TEXT,
                cleaned_content TEXT,
                name TEXT,
                gender TEXT,
                location TEXT,
                processed_date TIMESTAMP,
                source_file TEXT,
                sentiment_category TEXT,
                sentiment_confidence REAL,
                sentiment_stars INTEGER,
                top_category TEXT,
                category_confidence REAL,
                all_categories TEXT,
                entities TEXT,
                entity_count INTEGER
            )
        """)
        
        # Processing log table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS processing_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_name TEXT,
                processed_date TIMESTAMP,
                records_count INTEGER,
                processing_time_seconds REAL,
                status TEXT,
                error_message TEXT
            )
        """)
        
        # Visualization metadata table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS visualization_metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_file TEXT,
                created_date TIMESTAMP,
                total_visualizations INTEGER,
                report_path TEXT
            )
        """)
        
        conn.commit()
        conn.close()
        logger.info(f"✓ Database initialized at {self.db_path}")
    
    def save_results(self, df: pd.DataFrame, source_file: str, processing_time: float):
        """Save complete NLP results to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            processed_date = datetime.now().isoformat()
            
            # Insert all records
            for _, row in df.iterrows():
                cursor.execute("""
                    INSERT INTO nlp_results (
                        original_id, cleaned_content, name, gender, location,
                        processed_date, source_file,
                        sentiment_category, sentiment_confidence, sentiment_stars,
                        top_category, category_confidence, all_categories,
                        entities, entity_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    row.get('original_id', ''),
                    row.get('cleaned_content', ''),
                    row.get('name', ''),
                    row.get('gender', ''),
                    row.get('location', ''),
                    processed_date,
                    source_file,
                    row.get('sentiment_category', ''),
                    row.get('sentiment_confidence', 0),
                    row.get('sentiment_stars', 0),
                    row.get('top_category', ''),
                    row.get('category_confidence', 0),
                    row.get('all_categories', ''),
                    row.get('entities', ''),
                    row.get('entity_count', 0)
                ))
            
            # Log successful processing
            cursor.execute("""
                INSERT INTO processing_log 
                (file_name, processed_date, records_count, processing_time_seconds, status)
                VALUES (?, ?, ?, ?, ?)
            """, (source_file, processed_date, len(df), processing_time, "SUCCESS"))
            
            conn.commit()
            logger.info(f"✓ Saved {len(df)} records to database")
            return True
            
        except Exception as e:
            logger.error(f"Database error: {e}")
            cursor.execute("""
                INSERT INTO processing_log 
                (file_name, processed_date, records_count, status, error_message)
                VALUES (?, ?, ?, ?, ?)
            """, (source_file, processed_date, 0, "FAILED", str(e)))
            conn.commit()
            return False
        finally:
            conn.close()
    
    def log_visualizations(self, source_file: str, viz_count: int, report_path: str):
        """Log visualization generation"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO visualization_metadata 
            (source_file, created_date, total_visualizations, report_path)
            VALUES (?, ?, ?, ?)
        """, (source_file, datetime.now().isoformat(), viz_count, report_path))
        
        conn.commit()
        conn.close()


class VisualizationGenerator:
    """Automatically generates and saves all visualizations"""
    
    def __init__(self, output_folder: Path):
        self.output_folder = output_folder
        self.viz = GrievanceVisualizer()
    
    def generate_all(self, df: pd.DataFrame, source_file: str) -> dict:
        """Generate all visualizations and save as HTML/PNG"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_prefix = Path(source_file).stem
        viz_folder = self.output_folder / f"{file_prefix}_{timestamp}"
        viz_folder.mkdir(exist_ok=True)
        
        visualizations = {}
        viz_count = 0
        
        logger.info("📊 Generating visualizations...")
        
        # Define all visualizations to generate
        viz_methods = [
            # Sentiment
            ('sentiment_distribution', 'Sentiment Distribution'),
            ('sentiment_confidence_distribution', 'Sentiment Confidence'),
            ('sentiment_stars_breakdown', 'Star Ratings'),
            ('sentiment_by_gender', 'Sentiment by Gender'),
            ('sentiment_timeline', 'Sentiment Timeline'),
            ('sentiment_by_category', 'Sentiment by Category'),
            
            # Category
            ('category_distribution', 'Category Distribution'),
            ('category_confidence_violin', 'Category Confidence'),
            ('category_by_gender', 'Category by Gender'),
            ('category_location_heatmap', 'Category-Location Heatmap'),
            ('sentiment_category_matrix', 'Sentiment-Category Matrix'),
            
            # Entity
            ('entity_count_distribution', 'Entity Count Distribution'),
            ('top_entities', 'Top Entities'),
            ('entity_category_relationship', 'Entity-Category Relationship'),
            
            # Demographics
            ('gender_distribution', 'Gender Distribution'),
            ('top_locations', 'Top Locations'),
            ('text_length_distribution', 'Text Length Distribution'),
            
            # Advanced
            ('correlation_matrix', 'Correlation Matrix'),
            ('multi_metric_comparison', 'Multi-Metric Comparison')
        ]
        
        for method_name, title in viz_methods:
            try:
                method = getattr(self.viz, method_name)
                fig = method(df)
                
                if fig:
                    file_path = viz_folder / f"{method_name}.html"
                    fig.write_html(str(file_path))
                    visualizations[title] = str(file_path)
                    viz_count += 1
                    logger.info(f"  ✓ Generated: {title}")
            except Exception as e:
                logger.warning(f"  ⚠ Failed to generate {title}: {e}")
        
        logger.info(f"✓ Generated {viz_count} visualizations")
        return visualizations, viz_folder
    
    def generate_html_report(self, df: pd.DataFrame, visualizations: dict, 
                            viz_folder: Path, source_file: str, processing_time: float) -> str:
        """Generate comprehensive HTML report"""
        
        # Get summary statistics
        total_records = len(df)
        sentiment_counts = df['sentiment_category'].value_counts().to_dict() if 'sentiment_category' in df.columns else {}
        category_counts = df['top_category'].value_counts().head(5).to_dict() if 'top_category' in df.columns else {}
        
        html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NLP Analysis Report - {source_file}</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            padding: 40px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.3);
        }}
        .header {{
            text-align: center;
            margin-bottom: 40px;
            border-bottom: 3px solid #667eea;
            padding-bottom: 20px;
        }}
        h1 {{
            color: #667eea;
            font-size: 2.5rem;
            margin-bottom: 10px;
        }}
        .subtitle {{
            color: #666;
            font-size: 1.1rem;
        }}
        .summary-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 40px;
        }}
        .summary-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 25px;
            border-radius: 10px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        }}
        .summary-card h3 {{
            font-size: 0.9rem;
            opacity: 0.9;
            margin-bottom: 10px;
        }}
        .summary-card .value {{
            font-size: 2rem;
            font-weight: bold;
        }}
        .section {{
            margin-bottom: 40px;
        }}
        .section h2 {{
            color: #667eea;
            font-size: 1.8rem;
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 2px solid #eee;
        }}
        .viz-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 20px;
        }}
        .viz-card {{
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        .viz-card h3 {{
            color: #333;
            margin-bottom: 15px;
            font-size: 1.2rem;
        }}
        .viz-card iframe {{
            width: 100%;
            height: 500px;
            border: none;
            border-radius: 5px;
        }}
        .stats-table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
        }}
        .stats-table th, .stats-table td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #eee;
        }}
        .stats-table th {{
            background: #667eea;
            color: white;
            font-weight: 600;
        }}
        .stats-table tr:hover {{
            background: #f5f5f5;
        }}
        .footer {{
            text-align: center;
            margin-top: 40px;
            padding-top: 20px;
            border-top: 2px solid #eee;
            color: #666;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🔬 NLP Analysis Report</h1>
            <p class="subtitle">Automatic Grievance Analysis System</p>
            <p style="color: #999; margin-top: 10px;">Generated on {datetime.now().strftime("%B %d, %Y at %H:%M:%S")}</p>
        </div>

        <!-- Summary Statistics -->
        <div class="summary-grid">
            <div class="summary-card">
                <h3>📄 SOURCE FILE</h3>
                <div class="value">{source_file}</div>
            </div>
            <div class="summary-card">
                <h3>📊 TOTAL RECORDS</h3>
                <div class="value">{total_records}</div>
            </div>
            <div class="summary-card">
                <h3>⚡ PROCESSING TIME</h3>
                <div class="value">{processing_time:.1f}s</div>
            </div>
            <div class="summary-card">
                <h3>📈 VISUALIZATIONS</h3>
                <div class="value">{len(visualizations)}</div>
            </div>
        </div>

        <!-- Sentiment Summary -->
        <div class="section">
            <h2>💭 Sentiment Analysis Summary</h2>
            <table class="stats-table">
                <thead>
                    <tr>
                        <th>Sentiment Category</th>
                        <th>Count</th>
                        <th>Percentage</th>
                    </tr>
                </thead>
                <tbody>
        """
        
        for sentiment, count in sentiment_counts.items():
            percentage = (count / total_records * 100)
            html_content += f"""
                    <tr>
                        <td>{sentiment}</td>
                        <td>{count}</td>
                        <td>{percentage:.1f}%</td>
                    </tr>
            """
        
        html_content += """
                </tbody>
            </table>
        </div>

        <!-- Top Categories -->
        <div class="section">
            <h2>🏷️ Top Grievance Categories</h2>
            <table class="stats-table">
                <thead>
                    <tr>
                        <th>Category</th>
                        <th>Count</th>
                        <th>Percentage</th>
                    </tr>
                </thead>
                <tbody>
        """
        
        for category, count in category_counts.items():
            percentage = (count / total_records * 100)
            html_content += f"""
                    <tr>
                        <td>{category}</td>
                        <td>{count}</td>
                        <td>{percentage:.1f}%</td>
                    </tr>
            """
        
        html_content += """
                </tbody>
            </table>
        </div>

        <!-- All Visualizations -->
        <div class="section">
            <h2>📊 Interactive Visualizations</h2>
            <div class="viz-grid">
        """
        
        for title, path in visualizations.items():
            rel_path = Path(path).name
            html_content += f"""
                <div class="viz-card">
                    <h3>{title}</h3>
                    <iframe src="{rel_path}"></iframe>
                </div>
            """
        
        html_content += """
            </div>
        </div>

        <div class="footer">
            <p>🤖 Generated automatically by NLP Processing Pipeline</p>
            <p style="margin-top: 5px;">All visualizations are interactive - hover for details!</p>
        </div>
    </div>
</body>
</html>
        """
        
        report_path = viz_folder / "analysis_report.html"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        logger.info(f"✓ HTML report generated: {report_path}")
        return str(report_path)


class NLPProcessor:
    """Complete NLP processing with automatic storage and visualization"""
    
    def __init__(self, db_manager: DatabaseManager, viz_generator: VisualizationGenerator):
        logger.info("🚀 Initializing NLP models...")
        gpu_info = GPUUtil.get_gpu_info()
        if gpu_info["available"]:
            logger.info(f"✓ GPU detected: {gpu_info['device_name']}")
        else:
            logger.warning("⚠ No GPU detected, running on CPU")
        
        self.sentiment_analyzer = SentimentAnalyzer()
        self.classifier = FastMultilingualClassifier()
        self.ner = NamedEntityRecognizer()
        self.db_manager = db_manager
        self.viz_generator = viz_generator
        logger.info("✓ All NLP models ready\n")
    
    def process_file(self, file_path: Path):
        """Complete processing pipeline"""
        start_time = time.time()
        
        try:
            logger.info("="*70)
            logger.info(f"⚙ PROCESSING: {file_path.name}")
            logger.info("="*70)
            
            # Load data
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            df = pd.DataFrame(data)
            logger.info(f"📄 Loaded {len(df)} records")
            
            # Categories for classification
            categories = [
                "भ्रष्टाचार (Corruption)",
                "पूर्वाधार (Infrastructure)",
                "सार्वजनिक सेवा (Public Services)",
                "राजनीतिक मुद्दाहरू (Political Issues)",
                "कानून व व्यवस्था (Law and Order)",
                "स्वास्थ्य सेवा (Healthcare)",
                "शिक्षा (Education)",
                "वातावरण (Environment)",
                "यातायात (Transportation)",
                "मानव अधिकार (Human Rights)"
            ]
            
            texts = df['cleaned_content'].dropna().astype(str).tolist()
            
            # 1. SENTIMENT ANALYSIS
            logger.info("💭 Running sentiment analysis...")
            sentiment_results = self.sentiment_analyzer.analyze_batch(texts)
            for i, result in enumerate(sentiment_results):
                df.at[i, 'sentiment_category'] = result['category']
                df.at[i, 'sentiment_confidence'] = result['confidence']
                df.at[i, 'sentiment_stars'] = result['stars']
            logger.info("  ✓ Sentiment analysis complete")
            
            # 2. CLASSIFICATION
            logger.info("🏷️  Running classification...")
            classification_results = self.classifier.classify_batch(texts, categories)
            for i, result in enumerate(classification_results):
                df.at[i, 'top_category'] = result['top_category']
                df.at[i, 'category_confidence'] = result['top_score']
                df.at[i, 'all_categories'] = ', '.join([f"{label} ({score:.2f})" 
                                                        for label, score in 
                                                        zip(result['labels'][:3], result['scores'][:3])])
            logger.info("  ✓ Classification complete")
            
            # 3. NAMED ENTITY RECOGNITION
            logger.info("👤 Running NER...")
            ner_results = self.ner.extract_batch(texts)
            for i, entities in enumerate(ner_results):
                df.at[i, 'entities'] = ", ".join([e['text'] for e in entities])
                df.at[i, 'entity_count'] = len(entities)
            logger.info("  ✓ NER complete")
            
            processing_time = time.time() - start_time
            logger.info(f"⏱️  Processing completed in {processing_time:.2f}s")
            
            # 4. SAVE TO DATABASE
            logger.info("💾 Saving to database...")
            db_success = self.db_manager.save_results(df, file_path.name, processing_time)
            
            # 5. EXPORT TO CSV
            csv_path = RESULTS_FOLDER / f"results_{Path(file_path).stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            df.to_csv(csv_path, index=False, encoding='utf-8')
            logger.info(f"✓ CSV exported: {csv_path.name}")
            
            # 6. GENERATE VISUALIZATIONS
            logger.info("📊 Generating visualizations...")
            visualizations, viz_folder = self.viz_generator.generate_all(df, file_path.name)
            
            # 7. CREATE HTML REPORT
            logger.info("📄 Creating HTML report...")
            report_path = self.viz_generator.generate_html_report(
                df, visualizations, viz_folder, file_path.name, processing_time
            )
            
            # 8. LOG VISUALIZATION METADATA
            self.db_manager.log_visualizations(file_path.name, len(visualizations), report_path)
            
            # 9. MOVE PROCESSED FILE
            processed_path = PROCESSED_FOLDER / file_path.name
            file_path.rename(processed_path)
            logger.info(f"✓ Moved to: {processed_path}")
            
            logger.info("="*70)
            logger.info(f"✅ COMPLETE: {file_path.name}")
            logger.info(f"   📊 Database: {len(df)} records saved")
            logger.info(f"   📈 Visualizations: {len(visualizations)} generated")
            logger.info(f"   📄 Report: {Path(report_path).name}")
            logger.info(f"   💾 CSV: {csv_path.name}")
            logger.info("="*70 + "\n")
            
        except Exception as e:
            logger.error(f"❌ ERROR processing {file_path.name}: {e}")
            import traceback
            logger.error(traceback.format_exc())


class FileHandler(FileSystemEventHandler):
    """Watches for new JSON files"""
    
    def __init__(self, processor: NLPProcessor):
        self.processor = processor
    
    def on_created(self, event):
        if event.is_directory:
            return
        
        file_path = Path(event.src_path)
        if file_path.suffix.lower() == ".json":
            # Small delay to ensure file is fully written
            time.sleep(2)
            self.processor.process_file(file_path)


def main():
    """Main execution"""
    print("\n" + "="*70)
    print("🚀 FULLY AUTOMATIC NLP PROCESSING PIPELINE")
    print("   With Database Storage, Visualizations & HTML Reports")
    print("="*70 + "\n")
    
    # Initialize components
    db_manager = DatabaseManager(DB_PATH)
    viz_generator = VisualizationGenerator(VISUALIZATIONS_FOLDER)
    processor = NLPProcessor(db_manager, viz_generator)
    event_handler = FileHandler(processor)
    
    # Start file watcher
    observer = Observer()
    observer.schedule(event_handler, str(CLEANED_DATA_FOLDER), recursive=False)
    observer.start()
    
    logger.info(f"👁️  Watching: {CLEANED_DATA_FOLDER}")
    logger.info(f"💾 Database: {DB_PATH}")
    logger.info(f"📊 Visualizations: {VISUALIZATIONS_FOLDER}")
    logger.info(f"📄 Reports: {REPORTS_FOLDER}")
    logger.info(f"⏳ Waiting for new JSON files...\n")
    
    try:
        while True:
            time.sleep(CHECK_INTERVAL)
    except KeyboardInterrupt:
        logger.info("\n Stopping pipeline...")
        observer.stop()
    observer.join()
    logger.info("✅ Shutdown complete\n")


if __name__ == "__main__":
    main()