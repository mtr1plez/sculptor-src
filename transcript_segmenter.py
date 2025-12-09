# -*- coding: utf-8 -*-
import os
import json
import re
from pathlib import Path
from typing import List, Dict
from utils import load_config


class TranscriptSegmenter:
    """Разбивка транскрипта на микро-сегменты по пунктуации для динамичного монтажа"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.cfg = load_config(config_path)
        
        # Паттерны для разбивки
        self.split_patterns = [
            r'[.!?]+',      # Точка, восклицание, вопрос
            r'[,;—–-]+',    # Запятая, точка с запятой, тире
            r'[:]+',        # Двоеточие
        ]
        
        # Минимальная длина сегмента (слов)
        self.min_words = 3
        
        # Минимальная длина сегмента (секунд)
        self.min_duration = 1.0
    
    def load_transcript(self, transcript_path: str) -> List[Dict]:
        """Загрузка оригинального транскрипта"""
        with open(transcript_path, "r", encoding="utf-8") as f:
            return json.load(f)
    
    def estimate_word_timing(self, text: str, start: float, end: float) -> List[tuple]:
        """
        Оценка времени каждого слова в сегменте
        
        Args:
            text: Текст сегмента
            start: Начало сегмента
            end: Конец сегмента
        
        Returns:
            Список (слово, start_time, end_time)
        """
        words = text.split()
        if not words:
            return []
        
        duration = end - start
        time_per_word = duration / len(words)
        
        word_timings = []
        current_time = start
        
        for word in words:
            word_start = current_time
            word_end = current_time + time_per_word
            word_timings.append((word, word_start, word_end))
            current_time = word_end
        
        return word_timings
    
    def split_by_punctuation(self, text: str, word_timings: List[tuple]) -> List[Dict]:
        """
        Разбивка текста по пунктуации с сохранением таймингов
        
        Args:
            text: Оригинальный текст
            word_timings: Тайминги слов
        
        Returns:
            Список микро-сегментов с таймингами
        """
        # Находим все знаки пунктуации
        punctuation_pattern = r'([.!?,;:—–-]+)'
        
        # Разбиваем текст, сохраняя знаки препинания
        parts = re.split(punctuation_pattern, text)
        
        micro_segments = []
        word_index = 0
        current_phrase = []
        current_phrase_words = []
        
        for part in parts:
            part = part.strip()
            if not part:
                continue
            
            # Если это знак пунктуации
            if re.match(punctuation_pattern, part):
                if current_phrase:
                    # Завершаем текущую фразу
                    phrase_text = " ".join(current_phrase) + part
                    
                    if current_phrase_words:
                        phrase_start = current_phrase_words[0][1]
                        phrase_end = current_phrase_words[-1][2]
                        
                        micro_segments.append({
                            "text": phrase_text,
                            "start": phrase_start,
                            "end": phrase_end,
                            "duration": phrase_end - phrase_start,
                            "word_count": len(current_phrase)
                        })
                    
                    # Сброс
                    current_phrase = []
                    current_phrase_words = []
            else:
                # Это текст - добавляем слова
                words = part.split()
                for word in words:
                    if word_index < len(word_timings):
                        current_phrase.append(word)
                        current_phrase_words.append(word_timings[word_index])
                        word_index += 1
        
        # Добавляем последнюю фразу если есть
        if current_phrase and current_phrase_words:
            phrase_text = " ".join(current_phrase)
            phrase_start = current_phrase_words[0][1]
            phrase_end = current_phrase_words[-1][2]
            
            micro_segments.append({
                "text": phrase_text,
                "start": phrase_start,
                "end": phrase_end,
                "duration": phrase_end - phrase_start,
                "word_count": len(current_phrase)
            })
        
        return micro_segments
    
    def merge_short_segments(self, segments: List[Dict]) -> List[Dict]:
        """
        Объединение слишком коротких сегментов
        
        Args:
            segments: Список микро-сегментов
        
        Returns:
            Список с объединенными сегментами
        """
        if not segments:
            return []
        
        merged = []
        buffer = None
        
        for seg in segments:
            # Если сегмент слишком короткий или мало слов
            if seg['duration'] < self.min_duration or seg['word_count'] < self.min_words:
                if buffer is None:
                    buffer = seg
                else:
                    # Объединяем с предыдущим
                    buffer = {
                        "text": buffer['text'] + " " + seg['text'],
                        "start": buffer['start'],
                        "end": seg['end'],
                        "duration": seg['end'] - buffer['start'],
                        "word_count": buffer['word_count'] + seg['word_count']
                    }
            else:
                # Сегмент нормальный
                if buffer is not None:
                    # Сначала добавляем буфер
                    merged.append(buffer)
                    buffer = None
                merged.append(seg)
        
        # Добавляем оставшийся буфер
        if buffer is not None:
            if merged:
                # Объединяем с последним
                last = merged[-1]
                merged[-1] = {
                    "text": last['text'] + " " + buffer['text'],
                    "start": last['start'],
                    "end": buffer['end'],
                    "duration": buffer['end'] - last['start'],
                    "word_count": last['word_count'] + buffer['word_count']
                }
            else:
                merged.append(buffer)
        
        return merged
    
    def segment_transcript(
        self,
        transcript_path: str = None,
        output_path: str = None,
        min_duration: float = 1.0,
        min_words: int = 3
    ) -> List[Dict]:
        """
        Основная функция сегментации
        
        Args:
            transcript_path: Путь к оригинальному транскрипту
            output_path: Путь для сохранения сегментированного транскрипта
            min_duration: Минимальная длина сегмента (секунды)
            min_words: Минимальное количество слов в сегменте
        
        Returns:
            Список микро-сегментов
        """
        # Установка параметров
        self.min_duration = min_duration
        self.min_words = min_words
        
        # Дефолтные пути
        if transcript_path is None:
            transcript_path = os.path.join(
                self.cfg["paths"]["cache_dir"],
                "transcript.json"
            )
        
        if output_path is None:
            output_path = os.path.join(
                self.cfg["paths"]["cache_dir"],
                "transcript_segmented.json"
            )
        
        print("📄 Загружаю транскрипт...")
        original_transcript = self.load_transcript(transcript_path)
        
        original_duration = original_transcript[-1]["end"] if original_transcript else 0
        
        print(f"✅ Оригинальный транскрипт:")
        print(f"   Сегментов: {len(original_transcript)}")
        print(f"   Длительность: {original_duration:.1f}s")
        print(f"   Средняя длина: {original_duration / len(original_transcript):.1f}s\n")
        
        # Сегментация
        print("🔪 Разбиваю по пунктуации...")
        
        all_micro_segments = []
        
        for i, segment in enumerate(original_transcript):
            text = segment["text"]
            start = segment["start"]
            end = segment["end"]
            
            # Оцениваем тайминги слов
            word_timings = self.estimate_word_timing(text, start, end)
            
            # Разбиваем по пунктуации
            micro_segments = self.split_by_punctuation(text, word_timings)
            
            all_micro_segments.extend(micro_segments)
        
        print(f"   Создано {len(all_micro_segments)} микро-сегментов")
        
        # Объединяем слишком короткие
        print(f"\n🔗 Объединяю короткие сегменты (min {min_duration}s, {min_words} слов)...")
        final_segments = self.merge_short_segments(all_micro_segments)
        
        print(f"   Финальных сегментов: {len(final_segments)}")
        
        # Статистика
        final_duration = sum(s['duration'] for s in final_segments)
        avg_duration = final_duration / len(final_segments) if final_segments else 0
        
        print(f"\n📊 Результат:")
        print(f"   Сегментов: {len(original_transcript)} → {len(final_segments)}")
        print(f"   Средняя длина: {original_duration / len(original_transcript):.1f}s → {avg_duration:.1f}s")
        print(f"   Общая длительность: {final_duration:.1f}s")
        
        # Показываем примеры
        print(f"\n📝 Примеры сегментов:")
        for i, seg in enumerate(final_segments[:5]):
            print(f"   {i+1}. [{seg['duration']:.1f}s] {seg['text'][:60]}...")
        
        # Распределение по длительности
        duration_buckets = {
            "0-1s": 0,
            "1-2s": 0,
            "2-3s": 0,
            "3-5s": 0,
            "5+s": 0
        }
        
        for seg in final_segments:
            d = seg['duration']
            if d < 1:
                duration_buckets["0-1s"] += 1
            elif d < 2:
                duration_buckets["1-2s"] += 1
            elif d < 3:
                duration_buckets["2-3s"] += 1
            elif d < 5:
                duration_buckets["3-5s"] += 1
            else:
                duration_buckets["5+s"] += 1
        
        print(f"\n📊 Распределение по длительности:")
        for bucket, count in duration_buckets.items():
            print(f"   {bucket}: {count} ({count/len(final_segments)*100:.1f}%)")
        
        # Сохранение
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(final_segments, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Сохранено: {output_path}")
        
        return final_segments


def main():
    """Основной запуск"""
    
    print("🎬 Transcript Segmenter - Динамичная разбивка\n")
    
    segmenter = TranscriptSegmenter()
    
    # Проверка транскрипта
    transcript_path = os.path.join(
        segmenter.cfg["paths"]["cache_dir"],
        "transcript.json"
    )
    
    if not Path(transcript_path).exists():
        print("❌ transcript.json не найден!")
        print("   Сначала запусти: python src/audio_transcriber.py")
        return
    
    # Сегментация
    try:
        segments = segmenter.segment_transcript(
            min_duration=1.0,  # минимум 1 секунда
            min_words=3        # минимум 3 слова
        )
        
        print("\n✅ Готово! Теперь запусти:")
        print("   python src/gemini_director.py")
        print("\n💡 Gemini будет работать с микро-сегментами для максимальной динамики!")
        
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()