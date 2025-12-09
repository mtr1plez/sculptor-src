# -*- coding: utf-8 -*-
import json
import xml.etree.ElementTree as ET
from xml.dom import minidom
from pathlib import Path
from typing import Dict, List
from utils import load_config


class CharacterSequencesExporter:
    """
    Экспорт отдельных sequences для каждого персонажа в Premiere Pro XML
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        self.cfg = load_config(config_path)
    
    def load_character_frames(self, path: str) -> Dict[str, List[int]]:
        """Загрузка карты персонажей"""
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def load_scene_index(self, path: str) -> List[Dict]:
        """Загрузка индекса сцен"""
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def create_sequence_for_character(
        self,
        character_name: str,
        scene_ids: List[int],
        scenes_dict: Dict[int, Dict],
        video_path: str,
        fps: int,
        parent: ET.Element
    ):
        """Создание sequence для одного персонажа"""
        
        sequence = ET.SubElement(parent, 'sequence')
        
        # Имя sequence
        name = ET.SubElement(sequence, 'name')
        name.text = f"{character_name} - All Scenes"
        
        # UUID
        uuid = ET.SubElement(sequence, 'uuid')
        uuid.text = f"seq-{character_name.lower().replace(' ', '-')}"
        
        # Длительность (сумма всех сцен)
        total_frames = sum(
            int(scenes_dict[sid]['duration'] * fps)
            for sid in scene_ids if sid in scenes_dict
        )
        
        duration = ET.SubElement(sequence, 'duration')
        duration.text = str(total_frames)
        
        # Rate
        rate = ET.SubElement(sequence, 'rate')
        timebase = ET.SubElement(rate, 'timebase')
        timebase.text = str(fps)
        
        # Media
        media = ET.SubElement(sequence, 'media')
        
        # Video track
        video = ET.SubElement(media, 'video')
        track = ET.SubElement(video, 'track')
        
        # Clips
        timeline_position = 0
        
        for i, scene_id in enumerate(sorted(scene_ids)):
            if scene_id not in scenes_dict:
                continue
            
            scene = scenes_dict[scene_id]
            scene_start = scene['start_time']
            scene_end = scene['end_time']
            scene_duration_frames = int(scene['duration'] * fps)
            
            # Создаем clip
            clipitem = ET.SubElement(track, 'clipitem', id=f"{character_name}-clip-{i}")
            
            # Имя клипа
            clip_name = ET.SubElement(clipitem, 'name')
            clip_name.text = f"{character_name} - Scene {scene_id}"
            
            # Duration
            clip_duration = ET.SubElement(clipitem, 'duration')
            clip_duration.text = str(scene_duration_frames)
            
            # Rate
            clip_rate = ET.SubElement(clipitem, 'rate')
            clip_timebase = ET.SubElement(clip_rate, 'timebase')
            clip_timebase.text = str(fps)
            
            # Start/End на timeline
            start = ET.SubElement(clipitem, 'start')
            start.text = str(timeline_position)
            
            end = ET.SubElement(clipitem, 'end')
            end.text = str(timeline_position + scene_duration_frames)
            
            # In/Out в source video
            in_point = ET.SubElement(clipitem, 'in')
            in_point.text = str(int(scene_start * fps))
            
            out_point = ET.SubElement(clipitem, 'out')
            out_point.text = str(int(scene_end * fps))
            
            # File reference
            file_elem = ET.SubElement(clipitem, 'file', id=f"file-{character_name}-{i}")
            
            file_name = ET.SubElement(file_elem, 'name')
            file_name.text = Path(video_path).name
            
            pathurl = ET.SubElement(file_elem, 'pathurl')
            abs_path = Path(video_path).resolve()
            pathurl.text = f"file://localhost/{abs_path.as_posix()}"
            
            # Media info
            file_media = ET.SubElement(file_elem, 'media')
            file_video = ET.SubElement(file_media, 'video')
            
            video_char = ET.SubElement(file_video, 'samplecharacteristics')
            
            width = ET.SubElement(video_char, 'width')
            width.text = '1920'
            
            height = ET.SubElement(video_char, 'height')
            height.text = '1080'
            
            # Обновляем позицию
            timeline_position += scene_duration_frames
    
    def export_character_sequences(
        self,
        character_frames_path: str = None,
        scene_index_path: str = None,
        output_dir: str = None
    ) -> List[str]:
        """
        Основная функция экспорта - создает отдельный XML для каждого персонажа
        
        Args:
            character_frames_path: Путь к character_frames.json
            scene_index_path: Путь к scene_index.json
            output_dir: Папка для сохранения XML файлов
        
        Returns:
            Список путей к созданным XML файлам
        """
        # Дефолтные пути
        if character_frames_path is None:
            character_frames_path = Path(self.cfg["paths"]["cache_dir"]) / "character_frames.json"
        
        if scene_index_path is None:
            scene_index_path = Path(self.cfg["paths"]["cache_dir"]) / "scene_index.json"
        
        if output_dir is None:
            output_dir = Path(self.cfg["paths"]["project_root"]) / "output" / "characters"
        else:
            output_dir = Path(output_dir)
        
        print("📄 Загружаю данные...")
        
        # Загрузка
        character_frames = self.load_character_frames(character_frames_path)
        scene_index = self.load_scene_index(scene_index_path)
        
        # Создаем словарь сцен
        scenes_dict = {scene['id']: scene for scene in scene_index}
        
        # Фильтруем персонажей (без 'none')
        characters = {
            char: scenes 
            for char, scenes in character_frames.items() 
            if char != 'none' and scenes
        }
        
        print(f"✅ Найдено {len(characters)} персонажей:")
        for char, scenes in characters.items():
            print(f"   {char}: {len(scenes)} сцен")
        
        print("\n🎬 Создаю XML файлы...\n")
        
        # Создаем папку
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Видео и FPS
        video_path = self.cfg["paths"]["input_video"]
        fps = 24
        
        created_files = []
        
        # Создаем отдельный XML для каждого персонажа
        for char_name, scene_ids in characters.items():
            print(f"📹 Создаю XML для: {char_name} ({len(scene_ids)} сцен)")
            
            # Создание XML структуры
            xmeml = ET.Element('xmeml', version="5")
            project = ET.SubElement(xmeml, 'project')
            
            # Project name
            name = ET.SubElement(project, 'name')
            name.text = f"{char_name} - All Scenes"
            
            # Children (sequences container)
            children = ET.SubElement(project, 'children')
            
            # Создаем sequence для персонажа
            self.create_sequence_for_character(
                char_name,
                scene_ids,
                scenes_dict,
                video_path,
                fps,
                children
            )
            
            # Красивое форматирование
            xml_string = self._prettify_xml(xmeml)
            
            # Сохранение в отдельный файл
            safe_name = char_name.lower().replace(' ', '_')
            output_file = output_dir / f"{safe_name}.xml"
            
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(xml_string)
            
            created_files.append(str(output_file))
            print(f"   ✅ Сохранен: {output_file.name}")
        
        print(f"\n📊 Статистика:")
        print(f"   Создано XML файлов: {len(created_files)}")
        
        total_scenes = sum(len(scenes) for scenes in characters.values())
        print(f"   Всего сцен: {total_scenes}")
        print(f"\n📁 Все файлы в папке: {output_dir}")
        
        return created_files
    
    def _prettify_xml(self, elem: ET.Element) -> str:
        """Красивое форматирование XML"""
        rough_string = ET.tostring(elem, encoding='utf-8')
        reparsed = minidom.parseString(rough_string)
        return reparsed.toprettyxml(indent="  ", encoding="utf-8").decode('utf-8')


def main():
    """Основной запуск"""
    exporter = CharacterSequencesExporter()
    
    print("🎬 SculptorPro - Character Sequences Exporter\n")
    
    # Проверка наличия файлов
    character_frames_path = Path(exporter.cfg["paths"]["cache_dir"]) / "character_frames.json"
    scene_index_path = Path(exporter.cfg["paths"]["cache_dir"]) / "scene_index.json"
    
    if not character_frames_path.exists():
        print("❌ character_frames.json не найден!")
        print("   Сначала запусти: python src/character_detector.py")
        return
    
    if not scene_index_path.exists():
        print("❌ scene_index.json не найден!")
        print("   Сначала запусти: python src/video_indexer.py")
        return
    
    # Экспорт
    xml_files = exporter.export_character_sequences()
    
    print(f"\n📝 Как использовать:")
    print(f"   1. Открой Premiere Pro")
    print(f"   2. File → Import")
    print(f"   3. Выбери любой XML (например tyler.xml)")
    print(f"   4. Sequence с ВСЕМИ сценами этого персонажа появится в проекте!")
    print(f"\n💡 Каждый XML = отдельная подборка сцен для персонажа")
    print(f"\n📂 Созданные файлы:")
    for xml_file in xml_files:
        print(f"   • {Path(xml_file).name}")


if __name__ == "__main__":
    main()