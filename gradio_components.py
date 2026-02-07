# =============================================================================
# gradio_components.py
# =============================================================================
import gradio as gr
from config import DEFAULT_MAX_STUDIES, DEFAULT_MIN_RELEVANCE, DEFAULT_MIN_YEAR, DEFAULT_MAX_YEAR
import json
import logging
import os
import shutil



def create_filters_tab(callbacks, countries_list, sectors_list):
    """Create the Advanced Search tab"""
    with gr.Tab("🔍 Advanced Search", id="filters"):
        gr.Markdown("## Filter and Explore Studies")

        with gr.Row():
            with gr.Column():
                country_filter = gr.Dropdown(
                    choices=countries_list,
                    label="Countries",
                    multiselect=True,
                    interactive=True,
                )

                sector_filter = gr.Dropdown(
                    choices=sectors_list,
                    label="World Bank Sectors",
                    multiselect=True,
                    interactive=True,
                )

            with gr.Column():
                min_year_filter = gr.Number(
                    label="Minimum Publication Year",
                    value=DEFAULT_MIN_YEAR,
                    precision=0,
                )

                max_year_filter = gr.Number(
                    label="Maximum Publication Year",
                    value=DEFAULT_MAX_YEAR,
                    precision=0,
                )

            with gr.Column():
                rct_filter = gr.Checkbox(
                    label="Only Randomized Controlled Trials",
                    value=False,
                )

                min_sample_filter = gr.Number(
                    label="Minimum Sample Size",
                    value=None,
                    precision=0,
                )

        filter_btn = gr.Button("🔍 Apply Filters", variant="primary")

        filtered_results = gr.Markdown(label="Filtered Studies")

        filter_btn.click(
            callbacks.filter_studies,
            inputs=[
                country_filter,
                sector_filter,
                min_year_filter,
                max_year_filter,
                rct_filter,
                min_sample_filter,
            ],
            outputs=filtered_results,
        )


def create_about_tab():
    """Create the About tab"""
    with gr.Tab("ℹ️ About", id="about"):
        gr.Markdown(
            """
        ## About This Research Q&A System

        This system provides intelligent synthesis across thousands of research documents using:

        ### 🤖 **AI-Powered Analysis**
        - **Semantic Search**: Uses Google's Gemini embeddings to find relevant studies
        - **Smart Synthesis**: Combines findings across multiple studies with proper citations
        - **Rich Metadata**: Leverages 35+ metadata fields per document

        ### 📊 **Research Quality Metrics**
        - **Study Design**: RCTs, observational studies, mixed methods
        - **Validation Status**: Peer review and replication information

        ### 🌍 **Global Coverage**
        - Studies from fragile and conflict-affected states
        - Multiple World Bank sectors and regions
        - Comprehensive geographic and temporal coverage

        ### 🔬 **Advanced Features**
        - Interactive visualizations and maps
        - Advanced filtering and search capabilities
        - Academic-style citations with full context

        ---

        **Data Sources**: Research documents from development economics, impact evaluation, and policy studies

        **Technology**: Built with Gradio, FAISS, Google Gemini AI, and Plotly
        """
        )


# Removed Global Overview, Methodology Dashboard and Pivot Analysis tabs to shorten the UI


def create_qa_tab(callbacks, qa_synthesis_state):
    """Create the Q&A tab"""
    with gr.Tab("🤖 Ask Questions", id="qa"):
        gr.Markdown("## Ask questions about research methods, findings, or approaches in FCAS settings research")

        with gr.Row():
            with gr.Column(scale=2):
                question_input = gr.Textbox(
                    label="Research Question",
                    placeholder="e.g., 'What sampling strategies work best in conflict-affected areas?'",
                    lines=3,
                )

                # User overrides for synthesis
                max_studies_input = gr.Number(label="Max studies to include", value=DEFAULT_MAX_STUDIES, precision=0)
                min_relevance_input = gr.Slider(label="Min relevance threshold", minimum=0.0, maximum=1.0, value=DEFAULT_MIN_RELEVANCE, step=0.01)

                submit_btn = gr.Button("🔍 Search & Synthesise", variant="primary", size="lg")

            with gr.Column(scale=1):
                # Styled example box with a subtle background to distinguish it from main content
                example_html = """
                <div style="background: linear-gradient(90deg, #f5f7fb 0%, #eef4ff 100%); padding: 12px; border-radius: 8px; border: 1px solid rgba(3, 37, 76, 0.06);">
                    <h3 style="margin-top:0; margin-bottom:8px; color:#012069;">💡 Example Methodological Questions</h3>
                    <ul style="margin:0; padding-left:18px; color:#333; font-size:14px; line-height:1.45;">
                        <li>What sampling strategies work best in conflict-affected areas?</li>
                        <li>How do researchers ensure data quality during active conflict?</li>
                        <li>What are the ethical considerations for RCTs in fragile states?</li>
                        <li>How do researchers adapt survey instruments for low-literacy populations?</li>
                        <li>What methods are used to track mobile populations in FCAS?</li>
                        <li>How do studies address attrition bias in longitudinal FCAS research?</li>
                        <li>What proxy measures are used when direct measurement is impossible?</li>
                        <li>How do researchers validate self-reported data in conflict settings?</li>
                        <li>What approaches work for establishing counterfactuals in FCAS?</li>
                        <li>How do studies handle missing data due to displacement or conflict?</li>
                    </ul>
                </div>
                """
                gr.HTML(example_html)

        # Results
        with gr.Row():
            # Markdown output for the synthesis; give it an elem_id for custom styling
            answer_output = gr.Markdown(label="Synthesis", elem_id="synthesis_md")

        with gr.Row():
            # References output; also assign an elem_id for targeted styling
            references_output = gr.Markdown(label="References", elem_id="references_md")

        stats_output = gr.Markdown(label="Statistics")

        # Podcast script generation UI
        with gr.Row():
            episode_title = gr.Textbox(label="Episode Title (optional)")
            gen_script_btn = gr.Button("Generate Podcast Script", variant="secondary")

        # Control to request approximate number of segments (turns) in the episode
        with gr.Row():
            num_segments_input = gr.Slider(label="Approx. number of segments (turns)", minimum=1, maximum=30, step=1, value=6)
            gr.Markdown("<small>Higher values create more frequent speaker alternation; lower values give longer monologues.</small>")

        script_output = gr.Markdown(label="Podcast Script")
        script_file_output = gr.File(label="Download Script")
        # Non-spoken explanation about segmentation (shown in UI only)
        segmentation_note = gr.Markdown(label="Segmentation Note", value="")

        # Podcast episode generation UI
        with gr.Row():
            gen_episode_btn = gr.Button("Generate Podcast Episode", variant="primary")

        # Status message for episode generation (shows errors like missing ffmpeg)
        episode_status = gr.Markdown(label="Generation status", value="")

        # 🔧 Important: type="filepath" so Gradio renders returned paths
        episode_audio = gr.Audio(label="Podcast Episode", interactive=False, type="filepath")
        episode_file = gr.File(label="Download Episode")

        def show_thinking(question, max_studies, min_relevance):
            # Keep Generate Audio disabled while thinking
            return (
                "<span style='color:#0053A6; background-color:white; opacity:1; font-weight:bold; display:inline-block; padding:2px 8px;'>Thinking...</span>",
                "",
                "",
            )

        submit_btn.click(
            show_thinking,
            inputs=[question_input, max_studies_input, min_relevance_input],
            outputs=[answer_output, references_output, stats_output],
            queue=True,
        )

        def set_qa_synthesis(answer, references, stats, synthesis_state=None):
            # Pass through the provided synthesis state (fourth value) if present.
            # Also enable the Generate Audio button now that synthesis exists.
            try:
                # If no explicit synthesis_state was provided by the worker callback,
                # fall back to using the summarized stats text as a minimal state.
                if synthesis_state is None:
                    synthesis_state = stats
                return answer, references, stats, synthesis_state
            except Exception:
                return answer, references, stats, synthesis_state

        def qa_callback(q, max_studies, min_relevance):
            try:
                ms = int(max_studies) if max_studies is not None else None
            except Exception:
                ms = None
            try:
                mr = float(min_relevance) if min_relevance is not None else None
            except Exception:
                mr = None

            a, r, s = callbacks.answer_question(q, max_studies=ms, min_relevance=mr)
            # Store both the question and the answer in the synthesis state so
            # downstream buttons can access the original research question.
            synthesis_state = f"Research Question: {q}\n\n{a}"
            return a, r, s, synthesis_state

        submit_btn.click(
            qa_callback,
            inputs=[question_input, max_studies_input, min_relevance_input],
            outputs=[answer_output, references_output, stats_output, qa_synthesis_state],
            queue=True,
            preprocess=False,
            postprocess=set_qa_synthesis,
        )

        def generate_podcast_script_from_state(synthesis_text, title, num_segments):
            if not synthesis_text or synthesis_text.strip() == "":
                return "", None, ""
            # The synthesis state includes the stored 'Research Question: ...' prefix produced by qa_callback,
            # so create_podcast_script will detect and use it. No separate question_input is required here.
            script_text, saved_path = callbacks.create_podcast_script(synthesis_text, title=title, num_segments=num_segments)
            # Read the latest metadata file (if it exists) to extract the explanation we wrote in create_podcast_script.
            explanation = ''
            try:
                import glob, os
                metas = sorted(glob.glob(os.path.join('logs', 'podcast_script_meta_*.txt')), reverse=True)
                if metas:
                    with open(metas[0], 'r', encoding='utf-8') as mf:
                        # Read up to the first blank line as the explanation
                        lines = []
                        for ln in mf:
                            if ln.strip() == '':
                                break
                            lines.append(ln.rstrip('\n'))
                        explanation = '\n'.join(lines)
            except Exception:
                explanation = ''
            return script_text, saved_path, explanation

        gen_script_btn.click(
            generate_podcast_script_from_state,
            inputs=[qa_synthesis_state, episode_title, num_segments_input],
            outputs=[script_output, script_file_output, segmentation_note],
            queue=True,
        )

    def generate_episode_from_state(synthesis_text, title, num_segments):
        # Generator-style callback: yield an interim status so UI shows progress,
        # then perform backend work and yield the final result.
        try:
            logging.getLogger(__name__).info('generate_episode_from_state invoked; synthesis_text present=%s, title=%s, num_segments=%s', bool(synthesis_text), bool(title), num_segments)
        except Exception:
            pass

        # Immediately show a working status to the user
        yield None, None, 'Generating podcast episode...'

        if not synthesis_text or synthesis_text.strip() == "":
            yield None, None, "No synthesis text provided"
            return

        # Call generate_podcast_episode and accept either a 2/3/4-tuple result
        try:
            result = callbacks.generate_podcast_episode(
                synthesis_text, title=title, export_format='mp3', num_segments=num_segments
            )
        except Exception as e:
            yield None, None, f"Error generating episode: {e}"
            return

        # Normalize result; new shape is (path, err, provider, tts_path_used)
        provider = 'unknown'
        tts_path_used = 'unknown'
        try:
            # Try unpacking four values first
            episode_path, err, provider, tts_path_used = result
        except Exception:
            try:
                episode_path, err, provider = result
            except Exception:
                try:
                    episode_path, err = result
                except Exception:
                    yield None, None, f"Unexpected response from generate_podcast_episode: {result}"
                    return

        # If there was an error, return a status message
        if err:
            model_name = os.environ.get('TTS_MODEL', 'unknown')
            yield None, None, (
                f"Error generating episode: {err} (Provider: {provider}, path: {tts_path_used}) | model={model_name}"
            )
            return

        # Success: return path and a success message including provider, tts path, model
        model_name = os.environ.get('TTS_MODEL', 'unknown')
        yield episode_path, episode_path, f"Episode generated successfully"

    gen_episode_btn.click(
        generate_episode_from_state,
        inputs=[qa_synthesis_state, episode_title, num_segments_input],
        outputs=[episode_audio, episode_file, episode_status],
        queue=True,
    )
