# -*- coding: utf-8 -*-
import os
import json
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm

from gemini_director import GeminiDirector
from utils import load_config


class GeminiMatcher:
    """Финальный матчер: shots → конкретные кадры"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.cfg = load_config(config_path)
        self.director = GeminiDirector(config_path)
    
    def match_all_shots(
        self,
        shots_path: str = None,
        output_path: str = None
    ) -> List[Dict]:
        """
        Подбор кадров для всех shots
        
        Args:
            shots_path: Путь к gemini_shots.json
            output_path: Путь для сохранения edit_plan.json
        
        Returns:
            Edit plan с выбранными кадрами
        """
        # Дефолтные пути
        if shots_path is None:
            shots_path = os.path.join(
                self.cfg["paths"]["cache_dir"],
                "gemini_shots.json"
            )
        
        if output_path is None:
            output_path = os.path.join(
                self.cfg["paths"]["cache_dir"],
                "gemini_edit_plan.json"
            )
        
        # Проверка наличия файлов
        if not Path(shots_path).exists():
            raise FileNotFoundError(
                f"gemini_shots.json не найден: {shots_path}\n"
                "Сначала запусти: python src/gemini_director.py"
            )
        
        print("📄 Загружаю shots...")
        with open(shots_path, 'r', encoding='utf-8') as f:
            shots_data = json.load(f)
        
        shots = shots_data['shots']
        print(f"✅ Загружено {len(shots)} shots\n")
        
        # Загрузка эмбеддингов и фреймов
        frame_embeddings, frame_files = self.director.load_frame_embeddings()
        
        # Подбор кадров для каждого shot
        print("🎯 LEVEL 2: Подбираю кадры для каждого shot...\n")
        
        edit_plan = []
        
        for i, shot in enumerate(tqdm(shots, desc="Matching shots"), 1):
            print(f"\n[{i}/{len(shots)}] Shot: {shot['text'][:60]}...")
            print(f"  Type: {shot['shot_type']} | Duration: {shot['duration']}s")
            
            # Gemini подбирает кадры
            selected_frames = self.director.select_scenes_for_shot(
                shot,
                frame_embeddings,
                frame_files
            )
            
            # Формируем entry для edit plan
            if shot['shot_type'] == 'montage':
                # Для монтажа - несколько кадров
                for frame_data in selected_frames:
                    edit_plan.append({
                        'audio_text': shot['text'],
                        'frame_file': str(frame_data['frame']),
                        'shot_type': 'montage',
                        'position_in_montage': frame_data.get('position', 0),
                        'total_montage_shots': len(selected_frames),
                        'duration': shot['duration'] / len(selected_frames),
                        'mood': shot['mood'],
                        'visual_intent': shot['visual_intent']
                    })
            else:
                # Для обычных shots - один кадр
                frame_data = selected_frames[0]
                edit_plan.append({
                    'audio_text': shot['text'],
                    'frame_file': str(frame_data['frame']),
                    'shot_type': shot['shot_type'],
                    'duration': shot['duration'],
                    'mood': shot['mood'],
                    'visual_intent': shot['visual_intent'],
                    'confidence': frame_data.get('confidence', 'unknown'),
                    'reasoning': frame_data.get('reasoning', '')
                })
        
        # Сохранение edit plan
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(edit_plan, f, indent=2, ensure_ascii=False)
        
        print(f"\n\n💾 Edit plan сохранен: {output_path}")
        
        # Статистика
        print(f"\n📊 Статистика:")
        print(f"   Всего entries: {len(edit_plan)}")
        
        shot_types = {}
        for entry in edit_plan:
            st = entry['shot_type']
            shot_types[st] = shot_types.get(st, 0) + 1
        
        print(f"\n   По типам:")
        for st, count in shot_types.items():
            print(f"      {st}: {count}")
        
        total_duration = sum(e['duration'] for e in edit_plan)
        print(f"\n   Общая длительность: {total_duration:.1f}s")
        
        return edit_plan


def main():
    """Основной запуск"""
    
    print("🎬 GeminiMatcher - Scene Selection\n")
    
    try:
        matcher = GeminiMatcher()
        edit_plan = matcher.match_all_shots()
        
        print("\n✅ Готово! Теперь запусти рендер:")
        print("   python src/gemini_renderer.py")
    
    except FileNotFoundError as e:
        print(f"\n❌ Ошибка: {e}")
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()