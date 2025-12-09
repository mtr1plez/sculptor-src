# -*- coding: utf-8 -*-
import os
import json
from pathlib import Path
from typing import List, Dict
from moviepy.editor import VideoFileClip

from utils import load_config


class GeminiTimelineExporter:
    """Экспорт Gemini timeline.json для UI редактора"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.cfg = load_config(config_path)
    
    def load_edit_plan(self, edit_plan_path: str) -> List[Dict]:
        """Загрузка плана монтажа"""
        with open(edit_plan_path, "r", encoding="utf-8") as f:
            return json.load(f)
    
    def load_scene_index(self, scene_index_path: str) -> List[Dict]:
        """Загрузка индекса сцен"""
        with open(scene_index_path, "r", encoding="utf-8") as f:
            return json.load(f)
    
    def extract_scene_number(self, frame_file: str) -> int:
        """Извлечение номера сцены из пути"""
        filename = Path(frame_file).stem
        return int(filename.split('_')[1])
    
    def get_clip_color(self, shot_type: str) -> str:
        """Генерация цвета по типу shot'а"""
        colors = {
            'specific_moment': '#ef4444',    # красный - важные моменты
            'character_focus': '#3b82f6',   # синий - персонажи
            'montage': '#8b5cf6',           # фиолетовый - монтаж
            'establishing': '#10b981',      # зеленый - establishing
            'detail': '#f59e0b',            # оранжевый - детали
            'default': '#6b7280'            # серый - остальное
        }
        return colors.get(shot_type, colors['default'])
    
    def export_timeline(
        self,
        edit_plan_path: str = None,
        scene_index_path: str = None,
        output_path: str = None
    ) -> Dict:
        """
        Экспорт timeline.json для UI редактора
        
        Args:
            edit_plan_path: Путь к gemini_edit_plan.json
            scene_index_path: Путь к scene_index.json
            output_path: Путь для сохранения timeline.json
        
        Returns:
            Timeline структура
        """
        # Дефолтные пути
        if edit_plan_path is None:
            edit_plan_path = os.path.join(
                self.cfg["paths"]["cache_dir"],
                "gemini_edit_plan.json"
            )
        
        if scene_index_path is None:
            scene_index_path = os.path.join(
                self.cfg["paths"]["cache_dir"],
                "scene_index.json"
            )
        
        if output_path is None:
            output_path = os.path.join(
                self.cfg["paths"]["cache_dir"],
                "gemini_timeline.json"
            )
        
        print("📄 Загружаю данные...")
        
        # Проверка файлов
        for path, name in [
            (edit_plan_path, "gemini_edit_plan.json"),
            (scene_index_path, "scene_index.json")
        ]:
            if not Path(path).exists():
                raise FileNotFoundError(f"{name} не найден: {path}")
        
        edit_plan = self.load_edit_plan(edit_plan_path)
        scene_index = self.load_scene_index(scene_index_path)
        
        print(f"✅ Edit plan: {len(edit_plan)} entries")
        print(f"✅ Scene index: {len(scene_index)} сцен\n")
        
        # Загрузка видео для определения границ
        video_path = self.cfg["paths"]["input_video"]
        print(f"🎬 Загружаю видео: {Path(video_path).name}")
        
        try:
            source_video = VideoFileClip(video_path)
            video_duration = source_video.duration
            source_video.close()
            print(f"   Длительность: {video_duration:.2f}s\n")
        except Exception as e:
            print(f"⚠️ Ошибка загрузки видео: {e}")
            video_duration = 10000  # Fallback
        
        # Создание словаря сцен
        scenes_dict = {scene["id"]: scene for scene in scene_index}
        
        # Создание клипов
        print("🎞️ Создаю timeline структуру...")
        
        video_clips = []
        audio_clips = []
        current_timeline_pos = 0.0
        
        skipped = 0
        
        for i, entry in enumerate(edit_plan):
            duration = entry.get('duration', 3.0)
            
            # Пропускаем слишком короткие
            if duration < 0.1:
                skipped += 1
                continue
            
            # Получаем matched сцену
            try:
                scene_id = self.extract_scene_number(entry['frame_file'])
            except Exception as e:
                print(f"  ⚠️ Ошибка извлечения scene_id: {e}")
                skipped += 1
                continue
            
            if scene_id not in scenes_dict:
                print(f"  ⚠️ Сцена {scene_id} не найдена в индексе")
                skipped += 1
                continue
            
            scene = scenes_dict[scene_id]
            scene_start = scene["start_time"]
            scene_end = scene["end_time"]
            
            # Вычисляем границы расширения
            max_extend_left = min(scene_start, 10.0)
            max_extend_right = min(video_duration - scene_end, 30.0)
            
            shot_type = entry.get('shot_type', 'default')
            
            # Video clip
            video_clips.append({
                "id": f"v{i}",
                "text": entry.get('audio_text', '')[:100],  # Ограничение для UI
                "source_in": scene_start,
                "source_out": scene_start + duration,
                "timeline_start": current_timeline_pos,
                "duration": duration,
                "max_extend_left": max_extend_left,
                "max_extend_right": max_extend_right,
                "scene_id": scene_id,
                "shot_type": shot_type,
                "mood": entry.get('mood', ''),
                "visual_intent": entry.get('visual_intent', ''),
                "confidence": entry.get('confidence', 'unknown'),
                "reasoning": entry.get('reasoning', ''),
                "color": self.get_clip_color(shot_type)
            })
            
            # Audio clip (синхронно с видео)
            audio_clips.append({
                "id": f"a{i}",
                "text": entry.get('audio_text', ''),
                "source_in": current_timeline_pos,  # В аудио используем timeline позицию
                "source_out": current_timeline_pos + duration,
                "timeline_start": current_timeline_pos,
                "duration": duration,
                "color": "#10b981",
                "waveform": True
            })
            
            current_timeline_pos += duration
        
        print(f"✅ Создано {len(video_clips)} клипов")
        if skipped > 0:
            print(f"   Пропущено {skipped} (ошибки или слишком короткие)\n")
        
        # Формируем timeline
        timeline = {
            "project": self.cfg.get("current_project", "Unknown"),
            "source_video": video_path,
            "source_audio": self.cfg["paths"]["input_audio"],
            "total_duration": current_timeline_pos,
            "fps": 24,
            "pipeline": "gemini_director",  # Маркер что это Gemini timeline
            "tracks": [
                {
                    "id": "video-1",
                    "type": "video",
                    "name": "Gemini Video Track",
                    "clips": video_clips
                },
                {
                    "id": "audio-1",
                    "type": "audio",
                    "name": "Voice Track",
                    "clips": audio_clips
                }
            ]
        }
        
        # Сохранение
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(timeline, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Timeline сохранен: {output_path}")
        print(f"\n📊 Статистика:")
        print(f"   Всего клипов: {len(video_clips)}")
        print(f"   Длительность: {current_timeline_pos:.2f}s")
        
        # Статистика по типам
        shot_types = {}
        for clip in video_clips:
            st = clip['shot_type']
            shot_types[st] = shot_types.get(st, 0) + 1
        
        print(f"\n   По типам shots:")
        for st, count in shot_types.items():
            print(f"      {st}: {count}")
        
        print(f"\n   Проект: {timeline['project']}")
        
        return timeline


def main():
    """Основной запуск"""
    try:
        exporter = GeminiTimelineExporter()
        
        print("🎬 Gemini Timeline Exporter\n")
        
        timeline = exporter.export_timeline()
        
        print("\n✅ Готово! Теперь:")
        print("   1. Запусти премьерный XML экспортер:")
        print("      python src/gemini_premiere_xml.py")
        print("\n   Или для UI редактора:")
        print("   1. Запусти API: python api/server.py")
        print("   2. Запусти UI: cd ui && npm run dev")
        print("   3. Открой http://localhost:5173")
        
    except FileNotFoundError as e:
        print(f"\n❌ Ошибка: {e}")
        print("\n💡 Убедись что запущены:")
        print("   1. python src/gemini_director.py")
        print("   2. python src/gemini_matcher.py")
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()