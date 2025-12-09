# -*- coding: utf-8 -*-
import os
import json
import random
from pathlib import Path
from typing import List, Dict, Optional
from dotenv import load_dotenv
import google.generativeai as genai
from PIL import Image
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from utils import load_config


class GeminiDirector:
    """AI-режиссер на базе Gemini для умного монтажа"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.cfg = load_config(config_path)
        
        # Загрузка API ключа
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY не найден в .env файле")
        
        genai.configure(api_key=api_key)
        self.gemini = genai.GenerativeModel("gemini-2.0-flash-exp")
        
        # CLIP для pre-filtering
        print(f"🧠 Загружаю CLIP модель...")
        self.clip_model = SentenceTransformer(
            self.cfg["models"]["clip_model"],
            device=self.cfg["models"]["device"]
        )
        
        # Кэш для оптимизации
        self.shot_cache = {}
        
        print("✅ GeminiDirector инициализирован")
    
    def analyze_script(self, transcript_segments: List[Dict]) -> Dict:
        """
        LEVEL 1: Анализ скрипта и разбивка на shots
        
        Args:
            transcript_segments: Список сегментов транскрипта с таймингами
        
        Returns:
            Структура с shots
        """
        print("\n🎬 Gemini анализирует скрипт...")
        
        # Объединяем текст для анализа
        full_text = "\n".join([seg["text"] for seg in transcript_segments])
        
        # Создаем mapping для восстановления таймингов
        segment_map = []
        for seg in transcript_segments:
            segment_map.append({
                "text": seg["text"],
                "start": seg["start"],
                "end": seg["end"],
                "duration": seg["end"] - seg["start"]
            })
        
        prompt = f"""You are a professional video editor working on a video essay about a movie.

TRANSCRIPT (with timing info):
{full_text}

Your task: Analyze this transcript and create VISUAL INSTRUCTIONS for each paragraph/idea.

IMPORTANT: I will provide you with the exact timing from audio later. 
Your job is to specify WHAT should be on screen, not WHEN.

For each distinct idea/paragraph, specify:
1. **text**: The exact text chunk from transcript
2. **shot_type**: 
   - "specific_moment" = exact scene from movie (when narrator says "in this scene", "remember when", etc.)
   - "character_focus" = any scene with this character doing described action
   - "establishing" = wide shot showing location/setting
   - "detail" = close-up of object/face/detail
   - "montage" = series of quick cuts (for analyzing character arc, showing progression)

3. **visual_intent**: What should viewer SEE (be VERY specific!)

4. **search_hints**: Keywords to find this in movie footage (list of strings)

5. **mood**: Visual mood (tense, calm, action, dramatic, reflective, etc.)

6. **timestamp_hint**: (optional) When in movie this likely occurs

RULES:
- Break transcript into logical chunks (can be multiple sentences)
- When narrator references specific movie moment → "specific_moment"
- For general character analysis → "character_focus" or "montage"
- Match the NUMBER of chunks to natural paragraph breaks

Output ONLY valid JSON (no markdown):
{{
  "shots": [
    {{
      "text": "exact transcript chunk (can be 1-3 sentences)",
      "shot_type": "specific_moment",
      "visual_intent": "Miguel standing on skyscraper edge, dramatic wide shot",
      "search_hints": ["Miguel", "rooftop", "edge", "skyscraper", "wide shot"],
      "mood": "tense",
      "timestamp_hint": "movie opening"
    }}
  ]
}}"""

        try:
            response = self.gemini.generate_content(prompt)
            result_text = response.text.strip()
            
            # Очистка от markdown
            result_text = result_text.replace('```json', '').replace('```', '').strip()
            
            shots_data = json.loads(result_text)
            
            # ВАЖНО: Восстанавливаем реальные тайминги из транскрипта
            shots_with_timing = self._match_shots_to_timing(
                shots_data['shots'], 
                segment_map
            )
            
            print(f"✅ Скрипт разбит на {len(shots_with_timing)} shots")
            
            # Статистика
            shot_types = {}
            total_duration = 0
            for shot in shots_with_timing:
                st = shot['shot_type']
                shot_types[st] = shot_types.get(st, 0) + 1
                total_duration += shot['duration']
            
            print(f"   Общая длительность: {total_duration:.1f}s")
            
            print("\n📊 Распределение по типам:")
            for st, count in shot_types.items():
                print(f"   {st}: {count}")
            
            return {'shots': shots_with_timing}
        
        except Exception as e:
            print(f"❌ Ошибка анализа скрипта: {e}")
            print(f"Response text: {response.text if 'response' in locals() else 'N/A'}")
            raise
    
    def load_frame_embeddings(self) -> tuple[np.ndarray, List[Path]]:
        """Загрузка эмбеддингов и списка фреймов"""
        embeddings_path = os.path.join(
            self.cfg["paths"]["cache_dir"],
            "embeddings.npy"
        )
        frames_dir = self.cfg["paths"]["frames_dir"]
        
        print("📂 Загружаю эмбеддинги фреймов...")
        frame_embeddings = np.load(embeddings_path)
        
        frames_path = Path(frames_dir)
        frame_files = sorted([
            f for f in frames_path.iterdir() 
            if f.suffix.lower() in {'.jpg', '.jpeg', '.png'}
        ])
        
        print(f"✅ Загружено {len(frame_files)} фреймов")
        
        return frame_embeddings, frame_files
    
    def select_scenes_for_shot(
        self,
        shot: Dict,
        frame_embeddings: np.ndarray,
        frame_files: List[Path]
    ) -> List[Dict]:
        """
        LEVEL 2: Подбор конкретных сцен для shot'а
        
        Args:
            shot: Shot из analyze_script
            frame_embeddings: CLIP эмбеддинги всех фреймов
            frame_files: Список путей к фреймам
        
        Returns:
            Список выбранных фреймов с метаданными
        """
        shot_type = shot['shot_type']
        
        # Проверка кэша (только для неспецифичных shots)
        if shot_type in ['character_focus', 'establishing', 'detail']:
            cache_key = self._get_shot_signature(shot)
            if cache_key in self.shot_cache:
                print(f"  💾 Cache hit: {shot_type}")
                return self.shot_cache[cache_key]
        
        # Роутинг по типу
        if shot_type == "specific_moment":
            result = self._find_specific_moment(shot, frame_embeddings, frame_files)
        elif shot_type == "montage":
            result = self._build_montage(shot, frame_embeddings, frame_files)
        elif shot_type == "character_focus":
            result = self._find_character_shots(shot, frame_embeddings, frame_files)
        else:  # establishing, detail
            result = self._find_general_match(shot, frame_embeddings, frame_files)
        
        # Сохранение в кэш
        if shot_type not in ['specific_moment']:
            cache_key = self._get_shot_signature(shot)
            self.shot_cache[cache_key] = result
        
        return result
    
    def _match_shots_to_timing(
        self, 
        shots: List[Dict], 
        segment_map: List[Dict]
    ) -> List[Dict]:
        """
        Матчинг shots от Gemini к реальным таймингам из транскрипта
        
        Args:
            shots: Shots от Gemini (без таймингов)
            segment_map: Оригинальные сегменты с таймингами
        
        Returns:
            Shots с добавленными таймингами
        """
        full_transcript_text = " ".join([seg["text"] for seg in segment_map])
        
        shots_with_timing = []
        current_audio_pos = 0.0
        
        for shot in shots:
            shot_text = shot["text"].strip()
            
            # Находим этот текст в транскрипте
            # Простой подход: ищем перекрытие слов
            matched_segments = []
            shot_words = set(shot_text.lower().split())
            
            best_match_start = None
            best_match_segments = []
            
            # Перебираем окна сегментов
            for i in range(len(segment_map)):
                window_segments = []
                window_text = ""
                window_start = segment_map[i]["start"]
                window_end = segment_map[i]["end"]
                
                # Расширяем окно пока не покроем весь shot text
                for j in range(i, len(segment_map)):
                    window_segments.append(segment_map[j])
                    window_text += " " + segment_map[j]["text"]
                    window_end = segment_map[j]["end"]
                    
                    window_words = set(window_text.lower().split())
                    overlap = len(shot_words & window_words) / max(len(shot_words), 1)
                    
                    # Если нашли хорошее совпадение (>70% слов)
                    if overlap > 0.7:
                        if best_match_start is None or window_start < best_match_start:
                            best_match_start = window_start
                            best_match_segments = window_segments[:]
                        break
                    
                    # Если окно стало слишком большим, прекращаем
                    if len(window_segments) > 10:
                        break
            
            # Если нашли совпадение
            if best_match_segments:
                start_time = best_match_segments[0]["start"]
                end_time = best_match_segments[-1]["end"]
                duration = end_time - start_time
            else:
                # Fallback: используем следующие 3-5 секунд
                print(f"  ⚠️ Не нашел совпадение для: {shot_text[:50]}...")
                start_time = current_audio_pos
                duration = 4.0  # дефолтная длина
                end_time = start_time + duration
            
            # Создаем shot с таймингами
            shot_with_timing = shot.copy()
            shot_with_timing["audio_start"] = start_time
            shot_with_timing["audio_end"] = end_time
            shot_with_timing["duration"] = duration
            
            shots_with_timing.append(shot_with_timing)
            
            current_audio_pos = end_time
        
        return shots_with_timing
    
    def _get_shot_signature(self, shot: Dict) -> str:
        """Создание уникального ключа для кэширования"""
        hints = tuple(sorted(shot['search_hints']))
        return f"{shot['shot_type']}_{shot['mood']}_{hash(hints)}"
    
    def _clip_prefilter(
        self,
        search_hints: List[str],
        frame_embeddings: np.ndarray,
        top_k: int = 50
    ) -> np.ndarray:
        """CLIP pre-filtering для быстрого отбора кандидатов"""
        query = " ".join(search_hints)
        query_emb = self.clip_model.encode([query], normalize_embeddings=True)
        
        scores = frame_embeddings @ query_emb.T
        top_indices = np.argsort(scores.flatten())[-top_k:][::-1]
        
        return top_indices
    
    def _find_specific_moment(
        self,
        shot: Dict,
        frame_embeddings: np.ndarray,
        frame_files: List[Path]
    ) -> List[Dict]:
        """Поиск КОНКРЕТНОГО момента из фильма"""
        print(f"  🎯 Ищу specific moment: {shot['visual_intent'][:60]}...")
        
        # 1. CLIP pre-filter
        top_50_idx = self._clip_prefilter(shot['search_hints'], frame_embeddings, top_k=50)
        candidate_frames = [frame_files[i] for i in top_50_idx]
        
        # 2. Gemini Vision анализирует кандидатов (батчами по 10)
        best_match = None
        best_confidence = 0
        
        for batch_start in range(0, len(candidate_frames), 10):
            batch_frames = candidate_frames[batch_start:batch_start+10]
            batch_images = [Image.open(f) for f in batch_frames]
            
            prompt = f"""TASK: Find the EXACT movie moment.

DESCRIPTION: {shot['visual_intent']}
SEARCH HINTS: {', '.join(shot['search_hints'])}
TIMESTAMP HINT: {shot.get('timestamp_hint', 'unknown')}

You see {len(batch_images)} frames. Which ONE best matches this SPECIFIC moment?

Consider:
- Exact composition/pose matches?
- Character position matches description?
- Setting/background correct?
- This is THE moment, not just similar?

Return ONLY JSON:
{{
  "best_frame": 3,
  "confidence": "high",
  "reasoning": "exact match because..."
}}"""

            try:
                response = self.gemini.generate_content([prompt] + batch_images)
                result_text = response.text.strip()
                result_text = result_text.replace('```json', '').replace('```', '').strip()
                result = json.loads(result_text)
                
                confidence_score = {'high': 3, 'medium': 2, 'low': 1}.get(
                    result.get('confidence', 'low'), 1
                )
                
                if confidence_score > best_confidence:
                    best_confidence = confidence_score
                    best_match = {
                        'frame': batch_frames[result['best_frame']],
                        'confidence': result['confidence'],
                        'reasoning': result.get('reasoning', 'No reasoning provided')
                    }
            
            except Exception as e:
                print(f"    ⚠️ Ошибка в батче {batch_start}: {e}")
                continue
        
        if best_match:
            print(f"    ✓ Найдено (confidence: {best_match['confidence']})")
            print(f"      {best_match['reasoning'][:80]}...")
            return [best_match]
        else:
            # Fallback: берем лучший по CLIP
            print(f"    ⚠️ Gemini не нашел, fallback на CLIP")
            return [{'frame': candidate_frames[0], 'confidence': 'clip_fallback'}]
    
    def _build_montage(
        self,
        shot: Dict,
        frame_embeddings: np.ndarray,
        frame_files: List[Path]
    ) -> List[Dict]:
        """Построение монтажной последовательности"""
        print(f"  🎞️ Строю монтаж: {shot['visual_intent'][:60]}...")
        
        duration = shot['duration']
        num_shots = max(3, min(6, int(duration / 1.5)))  # 3-6 кадров
        
        # CLIP находит топ-100 релевантных
        top_100_idx = self._clip_prefilter(shot['search_hints'], frame_embeddings, top_k=100)
        candidate_frames = [frame_files[i] for i in top_100_idx]
        
        # Берем 30 случайных из топ-100
        sample_frames = random.sample(candidate_frames, min(30, len(candidate_frames)))
        images = [Image.open(f) for f in sample_frames]
        
        prompt = f"""TASK: Build a montage sequence.

THEME: {shot['visual_intent']}
MOOD: {shot['mood']}
NUMBER OF SHOTS NEEDED: {num_shots}

From these 30 frames, select {num_shots} that work together as a montage.

Montage principles:
- Visual variety (different angles, distances)
- Tells a progression
- Maintains mood: {shot['mood']}
- Avoid repetitive/similar shots

Return ONLY JSON:
{{
  "selected": [3, 12, 7, 19, 25],
  "sequence_logic": "progression description"
}}"""

        try:
            response = self.gemini.generate_content([prompt] + images)
            result_text = response.text.strip()
            result_text = result_text.replace('```json', '').replace('```', '').strip()
            result = json.loads(result_text)
            
            montage_frames = [
                {
                    'frame': sample_frames[idx],
                    'position': i,
                    'sequence_logic': result.get('sequence_logic', '')
                }
                for i, idx in enumerate(result['selected'][:num_shots])
            ]
            
            print(f"    ✓ Выбрано {len(montage_frames)} кадров")
            print(f"      {result.get('sequence_logic', '')[:80]}...")
            
            return montage_frames
        
        except Exception as e:
            print(f"    ⚠️ Ошибка монтажа: {e}")
            # Fallback: берем топ-N по CLIP
            return [
                {'frame': sample_frames[i], 'position': i}
                for i in range(num_shots)
            ]
    
    def _find_character_shots(
        self,
        shot: Dict,
        frame_embeddings: np.ndarray,
        frame_files: List[Path]
    ) -> List[Dict]:
        """Поиск кадров с персонажем (используем CLIP + легкую проверку Gemini)"""
        print(f"  👤 Ищу character focus: {shot['search_hints'][0] if shot['search_hints'] else 'unknown'}")
        
        # CLIP pre-filter
        top_20_idx = self._clip_prefilter(shot['search_hints'], frame_embeddings, top_k=20)
        candidate_frames = [frame_files[i] for i in top_20_idx]
        
        # Берем топ-5 по CLIP
        selected = candidate_frames[:5]
        
        # Gemini проверяет лучший из 5
        images = [Image.open(f) for f in selected]
        
        prompt = f"""Quick check: Which frame best shows {shot['visual_intent']}?

Return ONLY JSON: {{"best": 0}}"""

        try:
            response = self.gemini.generate_content([prompt] + images)
            result_text = response.text.strip()
            result_text = result_text.replace('```json', '').replace('```', '').strip()
            result = json.loads(result_text)
            
            best_idx = result.get('best', 0)
            print(f"    ✓ Выбран кадр {best_idx}")
            
            return [{'frame': selected[best_idx]}]
        
        except:
            # Fallback
            return [{'frame': selected[0]}]
    
    def _find_general_match(
        self,
        shot: Dict,
        frame_embeddings: np.ndarray,
        frame_files: List[Path]
    ) -> List[Dict]:
        """Общий поиск (establishing, detail) - только CLIP"""
        print(f"  🔍 General match: {shot['shot_type']}")
        
        top_10_idx = self._clip_prefilter(shot['search_hints'], frame_embeddings, top_k=10)
        
        # Берем лучший по CLIP
        best_frame = frame_files[top_10_idx[0]]
        
        return [{'frame': best_frame}]


def main():
    """Тестовый запуск GeminiDirector"""
    
    print("🎬 GeminiDirector - Test Run\n")
    
    director = GeminiDirector()
    
    # Сначала проверяем сегментированный транскрипт
    segmented_path = os.path.join(
        director.cfg["paths"]["cache_dir"],
        "transcript_segmented.json"
    )
    
    transcript_path = os.path.join(
        director.cfg["paths"]["cache_dir"],
        "transcript.json"
    )
    
    # Приоритет: сегментированный → оригинальный
    if Path(segmented_path).exists():
        print("✅ Используем сегментированный транскрипт (динамичный)")
        transcript_path = segmented_path
    elif Path(transcript_path).exists():
        print("⚠️ Используем оригинальный транскрипт")
        print("   Для большей динамики запусти: python src/transcript_segmenter.py\n")
    else:
        print("❌ transcript.json не найден!")
        print("   Сначала запусти: python src/audio_transcriber.py")
        return
    
    with open(transcript_path, 'r', encoding='utf-8') as f:
        transcript = json.load(f)
    
    # LEVEL 1: Анализ скрипта С ТАЙМИНГАМИ
    shots_data = director.analyze_script(transcript)  # Передаем весь transcript, не только текст!
    
    # Сохраняем результат
    output_path = os.path.join(
        director.cfg["paths"]["cache_dir"],
        "gemini_shots.json"
    )
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(shots_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Shots сохранены: {output_path}")
    print(f"\n✅ Теперь запусти: python src/gemini_matcher.py")


if __name__ == "__main__":
    main()