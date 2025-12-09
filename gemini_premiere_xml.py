# -*- coding: utf-8 -*-
import json
import xml.etree.ElementTree as ET
from xml.dom import minidom
from pathlib import Path
from typing import Dict, List
from utils import load_config


class GeminiPremiereXMLExporter:
    """
    Экспорт Gemini timeline в Final Cut Pro XML формат
    Совместим с Premiere Pro, DaVinci Resolve, Final Cut Pro
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        self.cfg = load_config(config_path)
    
    def export_timeline_to_xml(
        self,
        timeline_path: str = None,
        output_path: str = None
    ) -> str:
        """
        Экспорт gemini_timeline.json в Final Cut Pro XML
        
        Args:
            timeline_path: Путь к gemini_timeline.json
            output_path: Путь для сохранения XML
        
        Returns:
            Путь к созданному XML файлу
        """
        # Дефолтные пути
        if timeline_path is None:
            timeline_path = Path(self.cfg["paths"]["cache_dir"]) / "gemini_timeline.json"
        
        if output_path is None:
            output_path = Path(self.cfg["paths"]["project_root"]) / "output" / "gemini_premiere.xml"
        
        # Проверка существования timeline
        if not Path(timeline_path).exists():
            raise FileNotFoundError(
                f"Timeline не найден: {timeline_path}\n"
                "Сначала запусти: python src/gemini_timeline_exporter.py"
            )
        
        # Загрузка timeline
        print(f"📄 Загружаю timeline: {Path(timeline_path).name}")
        with open(timeline_path, 'r', encoding='utf-8') as f:
            timeline = json.load(f)
        
        print(f"✅ Timeline загружен")
        print(f"   Проект: {timeline.get('project', 'Unknown')}")
        print(f"   Pipeline: {timeline.get('pipeline', 'unknown')}")
        print(f"   Длительность: {timeline['total_duration']:.1f}s")
        print(f"   Клипов: {len(timeline['tracks'][0]['clips'])}\n")
        
        # Создание XML структуры
        print("🎬 Создаю Premiere Pro XML...")
        xmeml = self._create_xmeml_structure(timeline)
        
        # Красивое форматирование
        xml_string = self._prettify_xml(xmeml)
        
        # Сохранение
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(xml_string)
        
        print(f"✅ Premiere Pro XML экспортирован: {output_path}")
        
        return str(output_path)
    
    def _create_xmeml_structure(self, timeline: Dict) -> ET.Element:
        """Создание XML структуры Final Cut Pro"""
        
        # Root element
        xmeml = ET.Element('xmeml', version="5")
        
        # Project
        project = ET.SubElement(xmeml, 'project')
        
        # Project name
        name = ET.SubElement(project, 'name')
        name.text = f"{timeline.get('project', 'SculptorPro')} - Gemini Directed"
        
        # Children (sequences container)
        children = ET.SubElement(project, 'children')
        
        # Main sequence
        self._create_sequence(timeline, children)
        
        return xmeml
    
    def _create_sequence(self, timeline: Dict, parent: ET.Element) -> ET.Element:
        """Создание sequence (timeline) в XML"""
        
        sequence = ET.SubElement(parent, 'sequence')
        
        # Sequence properties
        name = ET.SubElement(sequence, 'name')
        name.text = f"{timeline.get('project', 'Project')} - Gemini Timeline"
        
        # UUID
        uuid = ET.SubElement(sequence, 'uuid')
        uuid.text = "gemini-timeline-001"
        
        duration = ET.SubElement(sequence, 'duration')
        duration.text = str(int(timeline['total_duration'] * timeline['fps']))
        
        # Rate (frame rate)
        rate = ET.SubElement(sequence, 'rate')
        timebase = ET.SubElement(rate, 'timebase')
        timebase.text = str(timeline.get('fps', 24))
        
        # Media
        media = ET.SubElement(sequence, 'media')
        
        # Video tracks
        video_section = ET.SubElement(media, 'video')
        video_tracks = [t for t in timeline['tracks'] if t['type'] == 'video']
        
        for track in video_tracks:
            self._create_video_track(track, video_section, timeline)
        
        # Audio tracks
        audio_section = ET.SubElement(media, 'audio')
        audio_tracks = [t for t in timeline['tracks'] if t['type'] == 'audio']
        
        for track in audio_tracks:
            self._create_audio_track(track, audio_section, timeline)
        
        return sequence
    
    def _create_video_track(
        self, 
        track: Dict, 
        parent: ET.Element,
        timeline: Dict
    ):
        """Создание video трека"""
        
        video_track = ET.SubElement(parent, 'track')
        
        # Track properties
        enabled = ET.SubElement(video_track, 'enabled')
        enabled.text = 'TRUE'
        
        locked = ET.SubElement(video_track, 'locked')
        locked.text = 'FALSE'
        
        # Clips
        for clip_data in track['clips']:
            self._create_video_clip(clip_data, video_track, timeline)
    
    def _create_video_clip(
        self,
        clip_data: Dict,
        parent: ET.Element,
        timeline: Dict
    ):
        """Создание video клипа с Gemini метаданными"""
        
        fps = timeline.get('fps', 24)
        
        clipitem = ET.SubElement(parent, 'clipitem', id=clip_data['id'])
        
        # Clip name с типом shot'а
        name = ET.SubElement(clipitem, 'name')
        shot_type = clip_data.get('shot_type', 'clip')
        clip_text = clip_data.get('text', 'Clip')[:40]
        name.text = f"[{shot_type}] {clip_text}"
        
        # Duration (в frames)
        duration = ET.SubElement(clipitem, 'duration')
        duration.text = str(int(clip_data['duration'] * fps))
        
        # Rate
        rate = ET.SubElement(clipitem, 'rate')
        timebase = ET.SubElement(rate, 'timebase')
        timebase.text = str(fps)
        
        # Start (timeline position в frames)
        start = ET.SubElement(clipitem, 'start')
        start.text = str(int(clip_data['timeline_start'] * fps))
        
        # End (timeline position + duration в frames)
        end = ET.SubElement(clipitem, 'end')
        end.text = str(int((clip_data['timeline_start'] + clip_data['duration']) * fps))
        
        # In point (source_in в frames)
        in_point = ET.SubElement(clipitem, 'in')
        in_point.text = str(int(clip_data['source_in'] * fps))
        
        # Out point (source_out в frames)
        out_point = ET.SubElement(clipitem, 'out')
        out_point.text = str(int(clip_data['source_out'] * fps))
        
        # File reference
        file_elem = ET.SubElement(clipitem, 'file', id=f"file-{clip_data['id']}")
        
        # File name
        file_name = ET.SubElement(file_elem, 'name')
        file_name.text = Path(timeline['source_video']).name
        
        # File path (абсолютный путь)
        pathurl = ET.SubElement(file_elem, 'pathurl')
        abs_path = Path(timeline['source_video']).resolve()
        pathurl.text = f"file://localhost/{abs_path.as_posix()}"
        
        # File rate
        file_rate = ET.SubElement(file_elem, 'rate')
        file_timebase = ET.SubElement(file_rate, 'timebase')
        file_timebase.text = str(fps)
        
        # File duration (placeholder)
        file_duration = ET.SubElement(file_elem, 'duration')
        file_duration.text = str(int(10000 * fps))
        
        # Media info
        media = ET.SubElement(file_elem, 'media')
        video_media = ET.SubElement(media, 'video')
        
        # Video characteristics
        video_char = ET.SubElement(video_media, 'samplecharacteristics')
        
        width = ET.SubElement(video_char, 'width')
        width.text = '1920'
        
        height = ET.SubElement(video_char, 'height')
        height.text = '1080'
        
        # MARKER с Gemini метаданными
        self._add_clip_marker(clipitem, clip_data, fps)
        
        # Link (связь с audio)
        link = ET.SubElement(clipitem, 'link')
        linkclipref = ET.SubElement(link, 'linkclipref')
        linkclipref.text = f"audio-{clip_data['id']}"
    
    def _add_clip_marker(self, clipitem: ET.Element, clip_data: Dict, fps: int):
        """Добавление маркера с Gemini метаданными"""
        
        # Маркер в начале клипа
        marker = ET.SubElement(clipitem, 'marker')
        
        # Comment с метаданными
        comment = ET.SubElement(marker, 'comment')
        
        # Формируем описание
        lines = []
        if clip_data.get('shot_type'):
            lines.append(f"Shot Type: {clip_data['shot_type']}")
        if clip_data.get('mood'):
            lines.append(f"Mood: {clip_data['mood']}")
        if clip_data.get('visual_intent'):
            lines.append(f"Intent: {clip_data['visual_intent'][:60]}")
        if clip_data.get('confidence'):
            lines.append(f"Confidence: {clip_data['confidence']}")
        if clip_data.get('reasoning'):
            lines.append(f"Reasoning: {clip_data['reasoning'][:80]}")
        
        comment.text = " | ".join(lines) if lines else "Gemini AI Shot"
        
        # In point (начало клипа)
        in_point = ET.SubElement(marker, 'in')
        in_point.text = '0'
        
        # Out point (конец клипа)
        out_point = ET.SubElement(marker, 'out')
        out_point.text = '-1'  # -1 = весь клип
        
        # Name
        marker_name = ET.SubElement(marker, 'name')
        marker_name.text = f"[{clip_data.get('shot_type', 'shot')}]"
    
    def _create_audio_track(
        self,
        track: Dict,
        parent: ET.Element,
        timeline: Dict
    ):
        """Создание audio трека"""
        
        audio_track = ET.SubElement(parent, 'track')
        
        # Track properties
        enabled = ET.SubElement(audio_track, 'enabled')
        enabled.text = 'TRUE'
        
        locked = ET.SubElement(audio_track, 'locked')
        locked.text = 'FALSE'
        
        # Clips
        for clip_data in track['clips']:
            self._create_audio_clip(clip_data, audio_track, timeline)
    
    def _create_audio_clip(
        self,
        clip_data: Dict,
        parent: ET.Element,
        timeline: Dict
    ):
        """Создание audio клипа"""
        
        fps = timeline.get('fps', 24)
        
        clipitem = ET.SubElement(parent, 'clipitem', id=f"audio-{clip_data['id']}")
        
        # Clip name
        name = ET.SubElement(clipitem, 'name')
        name.text = f"Audio: {clip_data.get('text', 'Clip')[:40]}"
        
        # Duration
        duration = ET.SubElement(clipitem, 'duration')
        duration.text = str(int(clip_data['duration'] * fps))
        
        # Rate
        rate = ET.SubElement(clipitem, 'rate')
        timebase = ET.SubElement(rate, 'timebase')
        timebase.text = str(fps)
        
        # Timeline positions
        start = ET.SubElement(clipitem, 'start')
        start.text = str(int(clip_data['timeline_start'] * fps))
        
        end = ET.SubElement(clipitem, 'end')
        end.text = str(int((clip_data['timeline_start'] + clip_data['duration']) * fps))
        
        # Source positions
        in_point = ET.SubElement(clipitem, 'in')
        in_point.text = str(int(clip_data['source_in'] * fps))
        
        out_point = ET.SubElement(clipitem, 'out')
        out_point.text = str(int(clip_data['source_out'] * fps))
        
        # File reference
        file_elem = ET.SubElement(clipitem, 'file', id=f"audio-file-{clip_data['id']}")
        
        file_name = ET.SubElement(file_elem, 'name')
        file_name.text = Path(timeline['source_audio']).name
        
        pathurl = ET.SubElement(file_elem, 'pathurl')
        abs_path = Path(timeline['source_audio']).resolve()
        pathurl.text = f"file://localhost/{abs_path.as_posix()}"
        
        # Audio rate
        audio_rate = ET.SubElement(file_elem, 'rate')
        audio_timebase = ET.SubElement(audio_rate, 'timebase')
        audio_timebase.text = str(fps)
        
        # Media info
        media = ET.SubElement(file_elem, 'media')
        audio_media = ET.SubElement(media, 'audio')
        
        # Audio characteristics
        audio_char = ET.SubElement(audio_media, 'samplecharacteristics')
        
        samplerate = ET.SubElement(audio_char, 'samplerate')
        samplerate.text = '48000'
        
        depth = ET.SubElement(audio_char, 'depth')
        depth.text = '16'
        
        # Source channel
        sourcetrack = ET.SubElement(clipitem, 'sourcetrack')
        
        media_type = ET.SubElement(sourcetrack, 'mediatype')
        media_type.text = 'audio'
    
    def _prettify_xml(self, elem: ET.Element) -> str:
        """Красивое форматирование XML"""
        rough_string = ET.tostring(elem, encoding='utf-8')
        reparsed = minidom.parseString(rough_string)
        
        return reparsed.toprettyxml(indent="  ", encoding="utf-8").decode('utf-8')


def main():
    """Основной запуск экспорта"""
    exporter = GeminiPremiereXMLExporter()
    
    print("🎬 Gemini → Premiere Pro XML Exporter\n")
    
    # Проверка наличия timeline.json
    timeline_path = Path(exporter.cfg["paths"]["cache_dir"]) / "gemini_timeline.json"
    
    if not timeline_path.exists():
        print("❌ gemini_timeline.json не найден!")
        print("   Сначала запусти: python src/gemini_timeline_exporter.py")
        return
    
    # Экспорт
    try:
        xml_path = exporter.export_timeline_to_xml()
        
        print(f"\n✅ Готово!")
        print(f"\n📝 Инструкция для Premiere Pro:")
        print(f"   1. Открой Premiere Pro")
        print(f"   2. File → Import")
        print(f"   3. Выбери: {xml_path}")
        print(f"   4. Sequence появится в проекте!")
        print(f"\n💡 Каждый клип имеет:")
        print(f"   • Название с типом shot'а ([specific_moment], [montage], etc.)")
        print(f"   • Маркер с Gemini метаданными (reasoning, mood, confidence)")
        print(f"   • Правильные тайминги и связи audio/video")
        print(f"\n📂 XML файл: {xml_path}")
    
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()