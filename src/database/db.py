import sqlite3
import json
from datetime import datetime
from pathlib import Path
import base64
import cv2
import numpy as np

class DetectionDB:
    """Clase para gestionar la base de datos de detecciones"""
    
    def __init__(self, db_path="data/detections.db"):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.init_db()
    
    def init_db(self):
        """Inicializa las tablas de la base de datos"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Tabla de análisis (imágenes/videos procesados)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                num_detections INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                metadata TEXT
            )
        ''')
        
        # Tabla de detecciones individuales
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id INTEGER,
                class_name TEXT NOT NULL,
                class_id INTEGER,
                confidence REAL NOT NULL,
                bbox_x1 INTEGER,
                bbox_y1 INTEGER,
                bbox_x2 INTEGER,
                bbox_y2 INTEGER,
                cropped_image_path TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (analysis_id) REFERENCES analyses (id)
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def save_detection(self, filename, file_type, detection_result):
        """
        Guarda los resultados de una detección en la base de datos
        
        Args:
            filename: Nombre del archivo procesado
            file_type: 'image' o 'video'
            detection_result: Resultado de process_image()
        
        Returns:
            int: ID del análisis guardado
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Guardar análisis
        metadata = json.dumps({
            "image_path": detection_result.get("image_path", ""),
            "num_detections": detection_result.get("num_detections", 0)
        })
        
        cursor.execute('''
            INSERT INTO analyses (filename, file_type, num_detections, metadata)
            VALUES (?, ?, ?, ?)
        ''', (filename, file_type, detection_result.get("num_detections", 0), metadata))
        
        analysis_id = cursor.lastrowid
        
        # Guardar cada detección individual
        detections = detection_result.get("detections", [])
        for det in detections:
            # Guardar imagen recortada
            cropped_path = None
            if det.get("cropped_image") is not None:
                cropped_dir = Path("data/detections_cropped")
                cropped_dir.mkdir(parents=True, exist_ok=True)
                cropped_path = str(cropped_dir / f"{analysis_id}_{len(detections)}_{det['class_name']}.jpg")
                cv2.imwrite(cropped_path, det["cropped_image"])
            
            bbox = det.get("bbox", [0, 0, 0, 0])
            cursor.execute('''
                INSERT INTO detections 
                (analysis_id, class_name, class_id, confidence, 
                 bbox_x1, bbox_y1, bbox_x2, bbox_y2, cropped_image_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                analysis_id,
                det.get("class_name", ""),
                det.get("class_id", 0),
                det.get("confidence", 0.0),
                bbox[0] if len(bbox) > 0 else 0,
                bbox[1] if len(bbox) > 1 else 0,
                bbox[2] if len(bbox) > 2 else 0,
                bbox[3] if len(bbox) > 3 else 0,
                cropped_path
            ))
        
        conn.commit()
        conn.close()
        
        return analysis_id
    
    def get_all_analyses(self):
        """Obtiene todos los análisis realizados"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, filename, file_type, num_detections, created_at
            FROM analyses
            ORDER BY created_at DESC
        ''')
        
        results = cursor.fetchall()
        conn.close()
        
        return [
            {
                "id": r[0],
                "filename": r[1],
                "file_type": r[2],
                "num_detections": r[3],
                "created_at": r[4]
            }
            for r in results
        ]
    
    def get_detections_by_analysis(self, analysis_id):
        """Obtiene todas las detecciones de un análisis"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, class_name, class_id, confidence, 
                   bbox_x1, bbox_y1, bbox_x2, bbox_y2, cropped_image_path
            FROM detections
            WHERE analysis_id = ?
            ORDER BY confidence DESC
        ''', (analysis_id,))
        
        results = cursor.fetchall()
        conn.close()
        
        return [
            {
                "id": r[0],
                "class_name": r[1],
                "class_id": r[2],
                "confidence": r[3],
                "bbox": [r[4], r[5], r[6], r[7]],
                "cropped_image_path": r[8]
            }
            for r in results
        ]
    
    def get_statistics(self):
        """Obtiene estadísticas generales"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Total análisis
        cursor.execute('SELECT COUNT(*) FROM analyses')
        total_analyses = cursor.fetchone()[0]
        
        # Total detecciones
        cursor.execute('SELECT COUNT(*) FROM detections')
        total_detections = cursor.fetchone()[0]
        
        # Detecciones por clase
        cursor.execute('''
            SELECT class_name, COUNT(*) as count, AVG(confidence) as avg_confidence
            FROM detections
            GROUP BY class_name
            ORDER BY count DESC
        ''')
        
        by_class = [
            {"class_name": r[0], "count": r[1], "avg_confidence": r[2]}
            for r in cursor.fetchall()
        ]
        
        conn.close()
        
        return {
            "total_analyses": total_analyses,
            "total_detections": total_detections,
            "detections_by_class": by_class
        }

