# =============================================================================
# gradio_callbacks.py
# =============================================================================
import pandas as pd
from visualisations import (
    create_world_map, create_interactive_data_explorer, 
    filter_and_analyze, create_pivot_analysis
)
import os
import logging
import importlib
import re
import shutil
from config import API_KEY

# Optional import for Google GenAI TTS (be defensive against multiple SDK shapes)
# Use dynamic importlib import to avoid static analysis errors when the SDK is
# not installed in the environment used by the editor.
genai = None
types = None
HAS_GENAI = False
for pkg in ('google.genai', 'google.generativeai', 'google.genai'):
    try:
        genai = importlib.import_module(pkg)
        # Try to load typed helpers from either package namespace
        try:
            types = importlib.import_module('google.genai.types')
        except Exception:
            try:
                types = importlib.import_module('google.generativeai.types')
            except Exception:
                types = None
        break
    except Exception:
        genai = None
        types = None

# Configure client if available; ignore configure failures
if genai is not None and hasattr(genai, 'configure'):
    try:
        genai.configure(api_key=API_KEY)
    except Exception:
        pass

HAS_GENAI = genai is not None
import wave

# Simple speaker/profile definitions to drive persona-based scripts and TTS
PROFILES = {
    'research_hosts': {
        'speakers': [
            {'name': 'Dr. Anya', 'voice_name': 'Kore', 'role': 'Lead researcher, analytical and evidence-focused.'},
            {'name': 'Liam', 'voice_name': 'Puck', 'role': 'Host and interviewer, curious and audience-facing.'}
        ],
        'default_briefing': 'Discuss research findings with clarity and emphasize practical implications and examples.'
    },
    'solo_expert': {
        'speakers': [
            {'name': 'Expert', 'voice_name': 'Kore', 'role': 'Authoritative, clear teacher who breaks down complex topics.'}
        ],
        'default_briefing': 'Explain the topic in an educational and accessible way.'
    }
}

class GradioCallbacks:
    def __init__(self, data_handler):
        self.data = data_handler.get_data()

    def get_column_choices(self):
        """Get available columns for pivot analysis"""
        if self.data['docs_df'].empty:
            return [], [], []
        
        df = self.data['docs_df']
        """Get available columns for pivot analysis"""
        if self.data['docs_df'].empty:
            return [], [], []
        
        df = self.data['docs_df']
        
        # Define potential categorical columns
        categorical_cols = []
        potential_categorical = [
            'world_bank_sector', 'research_design', 'data_collection_method',
            'analysis_type', 'study_countries', 'population', 'author_income_group',
            'has_validation', 'has_randomization', 'has_mixed_methods', 
            'has_advanced_analysis', 'world_bank_subsector', 'topic_summary'
        ]
        
        for col in potential_categorical:
            if col in df.columns and df[col].notna().sum() > 0:
                # Check if column has reasonable number of unique values (2-50)
                unique_count = df[col].nunique()
                if 2 <= unique_count <= 50:
                    categorical_cols.append(col)
        
        # Define potential numeric columns
        numeric_cols = []
        potential_numeric = [
            'publication_year', 'sample_numeric', 'rigor_score', 'sdg_number',
            'research_year', 'word_count'
        ]
        
        for col in potential_numeric:
            if col in df.columns:
                # Try to convert to numeric and check if we have valid values
                numeric_values = pd.to_numeric(df[col], errors='coerce')
                if numeric_values.notna().sum() > 0:
                    numeric_cols.append(col)
        
        all_cols = list(df.columns)
        
        return categorical_cols, numeric_cols, all_cols

    def create_pivot_analysis(self, row_var, col_var, value_var, agg_func):
        """Create pivot analysis with visualization"""
        try:
            from visualisations import create_pivot_analysis
            
            if not row_var or not col_var:
                return None, "Please select both row and column variables."
            
            if self.data['docs_df'].empty:
                return None, "No data available for analysis."
            
            # Check if variables exist
            df = self.data['docs_df']
            if row_var not in df.columns or col_var not in df.columns:
                return None, f"Selected variables not found in dataset."
            
            # Handle value variable
            if value_var == "None" or not value_var:
                value_var = None
            elif value_var not in df.columns:
                return None, f"Value variable '{value_var}' not found in dataset."
            
            # Create the pivot analysis
            result = create_pivot_analysis(df, row_var, col_var, value_var, agg_func)
            
            if result is None:
                return None, "Could not create pivot analysis. Check your variable selections."
            
            # Handle different return types
            if isinstance(result, tuple):
                fig, pivot_df = result
            else:
                fig = result
                pivot_df = None
            
            # Create summary text
            if pivot_df is not None:
                summary = f"**Pivot Analysis: {row_var} × {col_var}**\n\n"
                summary += f"- Rows: {len(pivot_df.index)} categories\n"
                summary += f"- Columns: {len(pivot_df.columns)} categories\n"
                summary += f"- Aggregation: {agg_func}\n"
                
                if value_var:
                    summary += f"- Value variable: {value_var}\n"
                
                # Add top findings
                if hasattr(pivot_df, 'values'):
                    total_sum = pivot_df.values.sum()
                    summary += f"- Total: {total_sum:.0f}\n"
                    
                    # Find max cell
                    max_idx = pivot_df.values.argmax()
                    max_row_idx, max_col_idx = divmod(max_idx, pivot_df.shape[1])
                    max_row = pivot_df.index[max_row_idx]
                    max_col = pivot_df.columns[max_col_idx]
                    max_val = pivot_df.values[max_row_idx, max_col_idx]
                    summary += f"- Highest value: {max_val:.1f} ({max_row} × {max_col})\n"
            else:
                summary = f"Pivot analysis completed for {row_var} × {col_var}"
            
            return fig, summary
            
        except Exception as e:
            error_msg = f"Error creating pivot analysis: {str(e)}"
            print(error_msg)  # For debugging
            return None, error_msg

    def create_overview_plots(self):
        """Create overview plots for the Global Overview tab"""
        try:
            import plotly.express as px
            
            world_map = create_world_map(self.data['docs_df'])
            
            # Simple sector analysis
            if 'world_bank_sector' in self.data['docs_df'].columns:
                sector_counts = self.data['docs_df']['world_bank_sector'].value_counts().head(10)
                sector_plot = px.bar(
                    x=sector_counts.values, 
                    y=sector_counts.index,
                    orientation='h',
                    title="Studies by World Bank Sector",
                    labels={'x': 'Number of Studies', 'y': 'Sector'}
                )
            else:
                sector_plot = None
            
            if 'research_design' in self.data['docs_df'].columns:
                design_counts = self.data['docs_df']['research_design'].value_counts().head(8)
                design_plot = px.pie(
                    values=design_counts.values,
                    names=design_counts.index,
                    title="Research Design Distribution"
                )
            else:
                design_plot = None
            
            return world_map, sector_plot, design_plot
            
        except Exception as e:
            print(f"Error creating overview plots: {e}")
            return None, None, None
    
    def create_methodology_analysis(self):
        result = create_interactive_data_explorer(self.data['docs_df'])
        if isinstance(result, tuple):
            return result[0]  # Return only the figure
        else:
            return result
        
    def filter_studies(self, countries, sectors, min_year, max_year, rct_only, min_sample):
        """Filter studies and return formatted results"""
        if self.data['docs_df'].empty:
            return "No data available for filtering."
        
        try:
            filters = {}
            
            if countries:
                filters['countries'] = countries
            if sectors:
                filters['sectors'] = sectors
            if min_year:
                filters['min_year'] = int(min_year)
            if max_year:
                filters['max_year'] = int(max_year)
            if rct_only:
                filters['has_rct'] = True
            if min_sample and min_sample > 0:
                filters['min_sample_size'] = int(min_sample)
            
            filtered_df = filter_and_analyze(self.data['docs_df'], **filters)
            
            if filtered_df is None or filtered_df.empty:
                return "No studies match your filters."
            
            # Format results
            results = []
            display_cols = ['title', 'authors', 'publication_year', 'study_countries', 
                           'world_bank_sector', 'research_design', 'sample_numeric']
            
            for _, row in filtered_df.head(20).iterrows():
                result_parts = []
                
                if 'title' in row:
                    result_parts.append(f"### {row['title']}")
                
                if 'authors' in row:
                    result_parts.append(f"- **Authors**: {row['authors']}")
                
                if 'publication_year' in row:
                    result_parts.append(f"- **Year**: {row['publication_year']}")
                
                if 'study_countries' in row:
                    result_parts.append(f"- **Countries**: {row['study_countries']}")
                
                if 'world_bank_sector' in row:
                    result_parts.append(f"- **Sector**: {row['world_bank_sector']}")
                
                if 'research_design' in row:
                    result_parts.append(f"- **Design**: {row['research_design']}")
                
                if 'sample_numeric' in row and pd.notna(row['sample_numeric']):
                    result_parts.append(f"- **Sample Size**: {int(row['sample_numeric'])}")
                
                if 'has_randomization' in row:
                    rct_status = 'Yes' if str(row['has_randomization']).lower() in ['true', 'yes', '1'] else 'No'
                    result_parts.append(f"- **RCT**: {rct_status}")
                
                results.append('\n'.join(result_parts))
            
            result_text = '\n\n'.join(results)
            
            if len(filtered_df) > 20:
                result_text += f"\n\n*... and {len(filtered_df) - 20} more studies*"
            
            return result_text
            
        except Exception as e:
            return f"Error filtering studies: {e}"

    def answer_question(self, question, max_studies: int = None, min_relevance: float = None):
        """Answer research question with synthesis"""

        import time
        time.sleep(2)  # Simulate processing delay for Gradio spinner

        if not self.data['synthesizer']:
            return "⚠️ System not initialized. Please check configuration.", "", ""

        if not question.strip():
            return "Please enter a research question.", "", ""
        
        try:
            # Pass optional overrides through to the synthesizer if provided
            if max_studies is not None or min_relevance is not None:
                result = self.data['synthesizer'].answer_research_question(query=question, max_studies=max_studies, min_relevance=min_relevance)
            else:
                result = self.data['synthesizer'].answer_research_question(query=question)
            
            # Handle different response types from new system
            if result['quality'] == 'out_of_scope':
                suggestions_text = ""
                if result['suggestions']:
                    suggestions_text = "\n\n**💡 Try queries like:**\n" + "\n".join([f"• {s}" for s in result['suggestions']])
                
                return f"⚠️ {result['answer']}{suggestions_text}", "", ""
            
            if result['quality'] == 'no_results':
                return "No relevant studies found. Try a broader query or different keywords.", "", ""
            
            if result['quality'] == 'insufficient':
                return f"⚠️ {result['answer']}", "", ""
            
            if result['study_count'] == 0:
                return "No relevant studies found. Try a broader query.", "", ""
            
            # Format the successful response
            answer = f"## 🔍 Research Synthesis\n\n{result['answer']}"
            
            references = f"## 📚 References\n\n{result['references']}"
            
            # Enhanced stats with quality info
            stats = f"**Studies analyzed:** {result['study_count']}"
            if 'quality_message' in result:
                stats += f"\n**Quality:** {result['quality_message']}"
            
            return answer, references, stats
            
        except Exception as e:
            self.logger = getattr(self, 'logger', logging.getLogger(__name__))
            self.logger.error(f"Error processing query: {e}")
            return f"Error processing query: {str(e)}", "", ""

    def synthesis_to_audio(self, synthesis_text: str, speakers: dict = None, out_path: str = None, profile: str = None):
        """Convert synthesized text to multi-speaker audio using Google GenAI TTS.

        Args:
            synthesis_text: The full text to convert to audio. Use simple speaker markers like 'Dr. Anya:' and 'Liam:' in the text to split speakers.
            speakers: Optional mapping of speaker name to prebuilt voice name, e.g. {'Dr. Anya': 'Kore', 'Liam': 'Puck'}.
            out_path: Optional output file path. If not provided, save to logs/qa_audio.mp3 with a timestamp.

        Returns:
            Tuple[str|None, str, str]: (path_to_audio_file or None, error_message or '', provider_name)
        """
        logger = getattr(self, 'logger', logging.getLogger(__name__))
        provider = 'unknown'
        # tts_path_used indicates which TTS path was used: 'multi-speaker'
        tts_path_used = 'unknown'

        if not HAS_GENAI:
            return None, "GenAI library not available or not configured. Install and set GOOGLE_API_KEY.", 'none', 'none'

        if not synthesis_text or not synthesis_text.strip():
            return None, "No synthesis text provided.", 'none', 'none'

        # Default speakers mapping; unless the caller explicitly provided a speakers dict,
        # use the defaults. Prefer `voice_name` from PROFILES (Gemini API), falling back
        # to legacy 'voice' if present. If the caller passes `speakers`, respect it as-is.
        default_hosts = {}
        try:
            for s in PROFILES.get('research_hosts', {}).get('speakers', []):
                name = s.get('name')
                vn = s.get('voice_name') or s.get('voice')
                if name and vn:
                    default_hosts[name] = vn
        except Exception:
            default_hosts = {}
        if not default_hosts:
            default_hosts = {'Dr. Anya': 'Kore', 'Liam': 'Puck'}
        if speakers is None:
            speakers = default_hosts.copy()

        # Build multi-speaker voice config by splitting text into segments by speaker labels.
        # Previously we only split on explicit newline-delimited "Name: text" lines.
        # That fails when the script is one paragraph with embedded markers like
        # 'Dr. Anya: ... Liam: ...' — so try a regex-based split using known
        # speaker names first, then fall back to the original line-based heuristic.
        import re
        segments = []
        speaker_names = list(speakers.keys()) if isinstance(speakers, dict) else []

        if speaker_names:
            # Build a case-insensitive regex that matches any known speaker name followed by ':'
            # Use word-boundary style matching to avoid accidental mid-word matches.
            escaped = [re.escape(s) for s in speaker_names]
            pattern = re.compile(r'(' + '|'.join(escaped) + r')\s*:\s*', flags=re.IGNORECASE)
            matches = list(pattern.finditer(synthesis_text))
            if matches:
                for i, m in enumerate(matches):
                    sp_raw = m.group(1).strip()
                    start = m.end()
                    end = matches[i + 1].start() if i + 1 < len(matches) else len(synthesis_text)
                    txt = synthesis_text[start:end].strip()
                    # Normalize speaker name to one of the provided keys (preserve case from mapping)
                    canonical = next((s for s in speaker_names if s.lower() == sp_raw.lower()), sp_raw)
                    if txt:
                        segments.append({'speaker': canonical, 'text': txt})

        # If we didn't detect any speaker markers with regex, fall back to line-based parsing
        if not segments:
            for line in synthesis_text.splitlines():
                line = line.strip()
                if not line:
                    continue
                m = re.match(r'^(.*?):\s*(.*)$', line)
                if m:
                    sp = m.group(1).strip()
                    txt = m.group(2).strip()
                    segments.append({'speaker': sp, 'text': txt})
                else:
                    # Attach orphan lines to previous segment if present
                    if segments:
                        segments[-1]['text'] = segments[-1]['text'] + ' ' + line
                    else:
                        # No speaker marker at all; assign to the first known speaker or a generic Host
                        default_sp = speaker_names[0] if speaker_names else 'Host'
                        segments.append({'speaker': default_sp, 'text': line})

        # Build speaker voice configs from the provided speakers mapping so we can
        # attempt a single multi-speaker request when supported by the provider.
        speaker_voice_configs = []
        try:
            if isinstance(speakers, dict):
                for name in speaker_names:
                    voice_name = speakers.get(name) or default_hosts.get(name) or list(default_hosts.values())[0]
                    svc = {'speaker': name, 'voice_config': {'prebuilt_voice_config': {'voice_name': voice_name}}}
                    speaker_voice_configs.append(svc)
        except Exception:
            # On any failure, fall back to at least one voice mapping using defaults
            for name in (speaker_names or [list(default_hosts.keys())[0]]):
                voice_name = default_hosts.get(name) if default_hosts.get(name) else list(default_hosts.values())[0]
                speaker_voice_configs.append({'speaker': name, 'voice_config': {'prebuilt_voice_config': {'voice_name': voice_name}}})

        tts_text = "\n".join([f"{s['speaker']}: {s['text']}" for s in segments])

        # Prepare output path
        if out_path is None:
            os.makedirs('logs', exist_ok=True)
            from datetime import datetime
            out_path = os.path.join('logs', f"qa_audio_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.mp3")

        # Use the centralized TTS adapter to generate audio bytes
        try:
            from tts_provider import generate_tts
        except Exception as e:
            logger.error('tts_provider not available: %s', e)
            return None, 'TTS provider not available.', provider, 'none'

        model_name = os.environ.get('TTS_MODEL', 'models/gemini-2.5-flash-preview-tts')

        # If there are multiple speaker segments, attempt a single multi-speaker
        # TTS generation call using the configured Gemini TTS model.
        # This matches the Gemini example that provides
        # a `multi_speaker_voice_config`.
        if len(segments) > 1:
            # Attempt a single multi-speaker generation using the configured Gemini TTS model.
            try:
                if len(speaker_voice_configs) > 1:
                    logger.info('Attempting single multi-speaker TTS generation for full script')
                    ms_bytes, ms_err, ms_provider = generate_tts(tts_text, speaker_voice_configs, model=model_name)
                    if ms_bytes and not ms_err:
                        try:
                            with open(out_path, 'wb') as f:
                                f.write(ms_bytes)
                        except Exception as e:
                            logger.error('Failed to write multi-speaker audio file: %s', e)
                            return None, str(e), ms_provider or provider, 'none'
                        tts_path_used = 'multi-speaker'
                        return out_path, '', ms_provider or provider, tts_path_used
                    else:
                        # Multi-speaker generation failed.
                        logger.error('Multi-speaker generation returned no audio or error: %s', ms_err)
                        return None, ms_err or 'Multi-speaker TTS failed.', ms_provider or provider, 'multi-speaker'
                else:
                    return None, 'Insufficient speaker voice configurations for multi-speaker TTS.', provider, 'multi-speaker'
            except Exception as e:
                logger.error('Multi-speaker generation attempt failed: %s', e)
                return None, str(e), provider, 'multi-speaker'

        # Single segment: try single multi-speaker call
        audio_bytes, err, provider = generate_tts(tts_text, speaker_voice_configs, model=model_name)
        if err or audio_bytes is None:
            logger.error('TTS generation failed: %s', err)
            return None, err or 'TTS provider error.', provider, 'unknown'

        try:
            with open(out_path, 'wb') as f:
                f.write(audio_bytes)
        except Exception as e:
            logger.error('Failed to write audio file: %s', e)
            return None, str(e), provider, 'none'

        tts_path_used = 'multi-speaker'
        return out_path, '', provider, tts_path_used

    def generate_podcast_episode(self, synthesis_text: str, title: str = None, hosts: list = None,
                                 host_voice_map: dict = None,
                                 segment_words: int = 60, output_path: str = None, export_format: str = 'mp3',
                                 num_segments: int = None):
        """Simplified Gemini-only multi-speaker podcast generation.

        This version performs a single multi-speaker TTS request using the
        configured Gemini TTS model and returns the generated file path.

        Notes:
        - Uses multi-speaker Gemini TTS exclusively.
        - No background music mixing.
        - Intentionally minimal to make multi-speaker flows easier to test.
        Returns: (output_path_or_None, error_message_or_empty, provider, tts_path_used)
        """
        logger = getattr(self, 'logger', logging.getLogger(__name__))

        # Basic input validation
        if not synthesis_text or not isinstance(synthesis_text, str) or not synthesis_text.strip():
            return None, 'No synthesis text provided.', 'none', 'none'

        # Build a simple host voice map from profile if not provided
        if host_voice_map is None:
            try:
                host_voice_map = {}
                for s in PROFILES.get('research_hosts', {}).get('speakers', []):
                    name = s.get('name')
                    vn = s.get('voice_name') or s.get('voice')
                    if name and vn:
                        host_voice_map[name] = vn
                if not host_voice_map:
                    host_voice_map = {'Dr. Anya': 'Kore', 'Liam': 'Puck'}
            except Exception:
                host_voice_map = {'Dr. Anya': 'Kore', 'Liam': 'Puck'}

        # Prepare output path
        if output_path is None:
            from datetime import datetime
            os.makedirs('logs', exist_ok=True)
            output_path = os.path.join('logs', f"podcast_episode_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.{export_format}")

        # Generate a clean script using the existing helper to normalize turns
        script_text, _ = self.create_podcast_script(synthesis_text, title=title, hosts=hosts, max_segment_words=segment_words, num_segments=num_segments)

        # Call synthesis_to_audio once with the host_voice_map and return result
        try:
            ms_path, ms_err, ms_provider, ms_tts_used = self.synthesis_to_audio(script_text, speakers=host_voice_map, out_path=output_path, profile=None)
            if ms_path and not ms_err:
                return ms_path, '', ms_provider or 'google.genai', ms_tts_used or 'multi-speaker'
            else:
                return None, ms_err or 'TTS failed (multi-speaker).', ms_provider or 'google.genai', ms_tts_used or 'multi-speaker'
        except Exception as e:
            logger.error('generate_podcast_episode (simplified) failed: %s', e)
            return None, str(e), 'google.genai', 'none'

    def create_podcast_script(self, synthesis_text: str, title: str = None, hosts: list = None, max_segment_words: int = 60, profile: str = 'research_hosts', question: str = None, num_segments: int = None):
        """Create a more natural alternating-speaker script from a block of text.

        Strategy:
        - Remove a trailing references section if present
        - Split into sentences using a simple regex
        - Group sentences into segments of roughly `max_segment_words` words
        - Alternate between two hosts (default 'Host A'/'Host B') to produce dialogue-style lines

        Returns: (script_text, script_path)
        """
        import re
        from datetime import datetime

        os.makedirs('logs', exist_ok=True)

        # Default to profile speakers for a conversational flow
        if profile and profile in PROFILES and (not hosts or len(hosts) < 2):
            hosts = [s['name'] for s in PROFILES[profile].get('speakers', [])]
        if not hosts or len(hosts) < 2:
            hosts = ['Host A', 'Host B']

        # Trim and remove references section if present (look for 'References' or '📚 References')
        src = synthesis_text.strip()
        ref_markers = ['\n📚 References', '\nReferences', '\n## References', '\n\nReferences']
        for m in ref_markers:
            if m in src:
                src = src.split(m)[0].strip()
                break

        # Remove leading markdown headings like '## 🔍 Research Synthesis ...' for cleaner speech
        src = re.sub(r"^#+\s.*\n", "", src)

        # If the text begins with a short heading like 'Research Synthesis ... Quality',
        # strip everything up through the word 'Quality' so the script starts after it.
        # This handles cases such as:
        #   'Research Synthesis 🟡 Moderate Quality\nThe findings are ...'
        # We'll only do this when the phrase appears near the start to avoid accidental removals.
        try:
            words = src.split()
            # Robustly detect the phrase 'Research Synthesis' near the start even if an emoji
            # or punctuation appears before it. We'll look for 'research' followed by 'synthesis'
            # within the first several tokens, and also find 'quality' within the first ~12 tokens.
            rs_pos = None
            max_rs_check = min(8, len(words))
            for i in range(max_rs_check):
                w = words[i].lower().strip('.,:;!()[]')
                if w == 'research':
                    # look for 'synthesis' after this position
                    for j in range(i + 1, min(i + 5, len(words))):
                        if words[j].lower().strip('.,:;!()[]') == 'synthesis':
                            rs_pos = i
                            break
                if rs_pos is not None:
                    break

            quality_idx = None
            for i, w in enumerate(words[:12]):
                if w.lower().strip('.,:;!()[]') == 'quality':
                    quality_idx = i
                    break

            # If we detected 'Research Synthesis' near the start and found 'Quality' shortly after,
            # strip everything up to and including 'Quality'. This ensures the script starts after that label.
            if rs_pos is not None and quality_idx is not None and quality_idx + 1 < len(words):
                src = ' '.join(words[quality_idx + 1:]).strip()
        except Exception:
            # On any unexpected error, leave src unchanged
            pass

        # Prefer an explicit `question` argument if provided (comes from the UI input).
        # Otherwise, fall back to detecting a 'Research Question:' marker inside the synthesis text.
        try:
            rq_line = None
            if question and question.strip():
                rq_line = question.strip().splitlines()[0]
            else:
                rq_match = None
                # Look for common markers at start of text
                for marker in ('Research Question:', 'Research question:', 'Research question', 'Research Question'):
                    if src.startswith(marker):
                        rq_match = src[len(marker):].strip()
                        break
                # Also allow the marker on its own line
                if rq_match is None:
                    for marker in ('\nResearch Question:', '\nResearch question:', '\nResearch Question', '\nResearch question'):
                        idx = src.find(marker)
                        if idx == 0:
                            rq_match = src[len(marker):].strip()
                            break
                if rq_match:
                    rq_line = rq_match.splitlines()[0].strip()

            if rq_line:
                if len(rq_line) > 200:
                    rq_line = rq_line[:197] + '...'
                intro = (f"Welcome to the podcast! We pick up the research question: \"{rq_line}\". "
                         "For this short briefing we focus on the most relevant studies selected from a synthesis over 5,000 FCAS studies funded by the FCDO that we analysed. "
                         "We find that ")
                # Clean the original synthesis text (so we don't accidentally strip the intro)
                try:
                    original_src = src
                    # Remove the original 'Research Question:' marker from the original text only
                    cleaned = re.sub(r'(?i)Research Question:\s*.*?(?:\n|$)', '', original_src, count=1).strip()
                except Exception:
                    cleaned = src
                # Remove any 'Research Synthesis' headings or inline markers from the original
                try:
                    cleaned = re.sub(r'(?im)^#{1,3}.*?Research\s+Synthesis.*?(?:\n|$)', '', cleaned)
                    cleaned = re.sub(r'(?i)🔍\s*Research\s+Synthesis[^\n]*', '', cleaned)
                    cleaned = re.sub(r'(?i)Research\s+Synthesis[^\n]*Quality[^\n]*', '', cleaned)
                except Exception:
                    pass
                # Prepend intro to the cleaned original source so the intro remains intact
                src = intro + ('\n' + cleaned if cleaned else '')
        except Exception:
            pass

        # Split into sentences (simple heuristic)
        sentence_end = re.compile(r'(?<=[.!?])\s+')
        sentences = [s.strip() for s in sentence_end.split(src) if s.strip()]

        # Group sentences into segments of approximate target length (words)
        segments = []
        current = []
        current_words = 0
        for s in sentences:
            wcount = len([w for w in s.split() if w.strip()])
            if current_words + wcount > max_segment_words and current:
                segments.append(' '.join(current))
                current = [s]
                current_words = wcount
            else:
                current.append(s)
                current_words += wcount
        if current:
            segments.append(' '.join(current))

        # If the user requested a specific number of segments, attempt to
        # rebalance the sentences into approximately that many segments.
        # We do this by distributing sentences evenly while trying to
        # respect the max_segment_words constraint where possible.
        try:
            if num_segments and isinstance(num_segments, int) and num_segments > 0:
                # If there are fewer sentences than requested segments, leave as-is
                if len(sentences) >= num_segments:
                    # target: roughly sentences_per_segment
                    per = max(1, len(sentences) // num_segments)
                    new_segments = []
                    cur = []
                    for i, s in enumerate(sentences):
                        cur.append(s)
                        if (i + 1) % per == 0 and len(new_segments) + 1 < num_segments:
                            new_segments.append(' '.join(cur))
                            cur = []
                    if cur:
                        new_segments.append(' '.join(cur))
                    # If we produced fewer/more segments than requested, merge/split conservatively
                    if len(new_segments) != num_segments:
                        # fallback: split original segments evenly by index
                        new_segments = []
                        chunk_size = max(1, len(segments) // num_segments)
                        for i in range(0, len(segments), chunk_size):
                            new_segments.append(' '.join(segments[i:i+chunk_size]))
                        # if still mismatch, pad by distributing empties
                        while len(new_segments) < num_segments:
                            new_segments.append('')
                        if len(new_segments) > num_segments:
                            # merge tail
                            tail = ' '.join(new_segments[num_segments-1:])
                            new_segments = new_segments[:num_segments-1] + [tail]
                    segments = [s.strip() for s in new_segments if s is not None]
        except Exception:
            # if any error occurs during rebalancing, keep original segments
            pass

        # Alternate hosts naturally
        lines = []
        for idx, seg in enumerate(segments):
            speaker = hosts[idx % len(hosts)]
            # Capitalize the first letter and ensure segment ends with a period
            seg = seg.strip()
            if seg and seg[-1] not in '.!?':
                seg = seg + '.'
            # Ensure we only emit one speaker marker per line. If the segment contains
            # embedded markers for other speakers (rare), split them into separate
            # lines so downstream TTS segmentation can assign voices correctly.
            import re
            # naive detection of other speaker markers like 'Name:' inside the segment
            inner = re.split(r'(?:(?:' + '|'.join([re.escape(h) for h in hosts]) + r')\s*:\s*)', seg)
            if len(inner) > 1:
                # inner[0] will be preamble, following items alternate markers/text; rebuild lines
                marker_iter = re.finditer(r'(' + '|'.join([re.escape(h) for h in hosts]) + r')\s*:\s*', seg)
                parts = []
                last_idx = 0
                for mi in marker_iter:
                    name = mi.group(1)
                    start = mi.end()
                    # find next marker start
                    next_m = next(marker_iter, None)
                    # reset iterator state by re-finding starting from this match's end
                    break
                # Fallback to simple append when above approach is complex: just emit the whole segment
                lines.append(f"{speaker}: {seg}")
            else:
                lines.append(f"{speaker}: {seg}")

        script_text = '\n'.join(lines)
        # Prepare a short explanation for humans about segmentation. IMPORTANT:
        # do NOT include this explanation in the spoken script; write it to a
        # separate metadata file so listeners don't hear developer notes.
        try:
            explanation = ''
            if num_segments and isinstance(num_segments, int) and num_segments > 0:
                explanation = (f"Note: this script has been divided into approximately {num_segments} segments. "
                               "Each segment represents a short turn in the conversation. "
                               "You can increase the number for more rapid alternation between hosts, "
                               "or decrease it for longer monologues.")
            else:
                explanation = ("Note: the script was segmented automatically based on target segment length. "
                               "Specify `num_segments` to request an approximate number of segments.")
            # We intentionally do NOT prepend `explanation` to `script_text` to avoid
            # synthesis of this metadata. The explanation will be written to a
            # metadata file alongside the script below.
        except Exception:
            explanation = ''
        # Append a closing paragraph spoken by the last host
        try:
            closer = hosts[-1] if hosts else 'Host'
            closing_paragraph = (
                "Thank you for listening. We hope this briefing has been useful — evidence matters because it helps improve lives and shape better policy. "
                "This work is supported by the Research Commissioning Centre, run by 3ie in partnership with the University of Birmingham, and funded by the UK government through the Foreign, Commonwealth & Development Office (FCDO). "
                "See you in the next episode.\n\n"
                "Disclaimer: This podcast has been generated using generative AI. While we make every effort to ensure accuracy, the content may contain errors or omissions. Please contact us if you find any issues so we can correct them."
            )
            script_text = script_text + '\n' + f"{closer}: {closing_paragraph}"
        except Exception:
            pass
        script_path = os.path.join('logs', f"podcast_script_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.txt")
        try:
            with open(script_path, 'w', encoding='utf-8') as f:
                f.write(script_text)
        except Exception:
            script_path = None

        # Write metadata (explanation and script path) to a separate file so it
        # does not become part of the spoken audio. This preserves the info for
        # users inspecting generated artifacts.
        try:
            meta_path = os.path.join('logs', f'podcast_script_meta_{datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")}.txt')
            with open(meta_path, 'w', encoding='utf-8') as mf:
                if explanation:
                    mf.write(explanation + '\n\n')
                mf.write('Script path: ' + (script_path or 'unknown') + '\n')
        except Exception:
            # Non-fatal: metadata failure should not block script generation
            pass

        return script_text, script_path

        