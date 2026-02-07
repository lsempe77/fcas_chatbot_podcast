"""Hardened TTS provider adapter.
- Robustly attempts to initialize GenAI client (google.genai / google.generativeai).
- If client or API key is missing, returns a clear, actionable error instead of an AttributeError.
- Keeps a local testing stub controlled by USE_TTS_STUB=1.
"""
import logging
import base64
import json
import importlib
import os
import datetime
import wave
from io import BytesIO
logger = logging.getLogger(__name__)
# Attempt to import known GenAI SDK packages defensively
genai = None
types = None
_client = None
for pkg in ('google.genai', 'google.generativeai', 'google.genai'):
    try:
        genai = importlib.import_module(pkg)
        # Try to load typed helpers if present
        try:
            types = importlib.import_module(pkg + '.types')
        except Exception:
            types = None
        break
    except Exception:
        genai = None
        types = None
# Try to instantiate a client in several common shapes. Use environment variables for keys.
def _init_client():
    global _client, genai
    if _client is not None:
        logger.debug(f'Reusing cached client: {_client}')
        return _client
    api_key = os.environ.get('GOOGLE_API_KEY') or os.environ.get('GEMINI_API_KEY') or os.environ.get('API_KEY')
    logger.info(f'Initializing GenAI client with API key present: {api_key is not None}')
    if genai is None:
        # No SDK loaded
        logger.debug('No GenAI SDK module found (google.genai / google.generativeai).')
        _client = None
        return None
    try:
        # Some SDKs expose Client at module level
        if hasattr(genai, 'Client'):
            logger.info('Found genai.Client, attempting to initialize')
            try:
                _client = genai.Client(api_key=api_key) if api_key else genai.Client()
                logger.info(f'Client initialized successfully: {type(_client)}')
                return _client
            except Exception as e:
                logger.warning(f'Failed to initialize genai.Client: {e}')
                # fallthrough to other shapes
                pass
        # Some SDKs expose a nested client factory
        if getattr(genai, 'client', None) is not None and hasattr(genai.client, 'Client'):
            logger.info('Found genai.client.Client, attempting to initialize')
            try:
                _client = genai.client.Client(api_key=api_key) if api_key else genai.client.Client()
                logger.info(f'Nested client initialized successfully: {type(_client)}')
                return _client
            except Exception as e:
                logger.warning(f'Failed to initialize genai.client.Client: {e}')
                pass
        # Some library APIs are module-shaped (resp = genai)
        logger.warning('No proper Client class found, falling back to module')
        _client = genai
        return _client
    except Exception as e:
        logger.error(f'Unexpected error in _init_client: {e}')
        _client = None
        return None
# Initialize at import time where possible (safe no-op if SDK not installed)
_init_client()
def _safe_serialize(obj, max_len=2000):
    try:
        if obj is None:
            return None
        if isinstance(obj, (str, int, float, bool)):
            s = str(obj)
            return s if len(s) <= max_len else s[:max_len] + '...'
        if isinstance(obj, (dict, list)):
            try:
                return json.dumps(obj, default=lambda o: repr(o))[:max_len]
            except Exception:
                return repr(obj)[:max_len]
        return repr(obj)[:max_len]
    except Exception:
        return '<unserializable>'
def generate_tts(text: str, speaker_voice_configs=None, model: str = 'models/gemini-2.5-flash-preview-tts', text_generation_model: str | None = None):
    """Generate TTS audio bytes for `text` using model.
    Returns: (audio_bytes or None, error_message or '', provider_name)
    """
    provider = 'unknown'
    # No local stubs or fallbacks allowed: require a GenAI SDK and API key.
    # Ensure we have a client and it's capable of models.generate_content (or similar)
    client = _init_client()
    if client is None:
        msg = (
            "GenAI client not configured or SDK not installed. "
            "This adapter requires the official Google GenAI SDK and a configured API key via GOOGLE_API_KEY or GEMINI_API_KEY."
        )
        logger.error(msg)
        return None, msg, 'none'
    # Defensive check for models API
    if not (hasattr(client, 'models') or hasattr(client, 'GenerativeModel') or hasattr(client, 'generate') or hasattr(client, 'generate_content')):
        msg = (
            "GenAI client present but does not expose a models.generate_content API. "
            "Your installed SDK may be an unexpected version. Ensure you have a compatible Google GenAI SDK."
        )
        logger.error(msg)
        return None, msg, 'none'
    # Try to call the models generate API carefully and extract audio
    try:
        # Build config based on whether we have speaker configurations
        config = {'response_modalities': ['AUDIO']}
        
        if speaker_voice_configs and len(speaker_voice_configs) > 0:
            logger.info(f'Building multi-speaker config for {len(speaker_voice_configs)} speakers')
            # Add speech config for multi-speaker TTS
            if types is not None and hasattr(types, 'SpeakerVoiceConfig') and hasattr(types, 'VoiceConfig') and hasattr(types, 'PrebuiltVoiceConfig') and hasattr(types, 'SpeechConfig') and hasattr(types, 'MultiSpeakerVoiceConfig'):
                logger.info('Using typed objects for speech config')
                # Use typed objects if available
                speaker_configs = []
                for svc in speaker_voice_configs:
                    speaker_configs.append(
                        types.SpeakerVoiceConfig(
                            speaker=svc['speaker'],
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                    voice_name=svc['voice_config']['prebuilt_voice_config']['voice_name']
                                )
                            )
                        )
                    )
                
                config['speech_config'] = types.SpeechConfig(
                    multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                        speaker_voice_configs=speaker_configs
                    )
                )
            else:
                logger.warning('Types module not available or missing TTS types, using dict fallback')
                # Fallback to dict structure if types not available
                config['speech_config'] = {
                    'multi_speaker_voice_config': {
                        'speaker_voice_configs': speaker_voice_configs
                    }
                }

        logger.info(f'Calling TTS API with config keys: {list(config.keys())}')

        # Preferred pathway: client.models.generate_content if available
        if hasattr(client, 'models') and hasattr(client.models, 'generate_content'):
            logger.info('Using client.models.generate_content pathway')
            resp = client.models.generate_content(model=model, contents=text, config=config)
        elif hasattr(client, 'GenerativeModel'):
            logger.info('Using client.GenerativeModel pathway')
            model_obj = client.GenerativeModel(model)
            resp = model_obj.generate_content(text, generation_config=config)
        elif hasattr(client, 'generate_content'):
            logger.warning('Falling back to client.generate_content (older API)')
            resp = client.generate_content(model=model, contents=text, config=config)
        elif hasattr(client, 'generate'):
            logger.warning('Falling back to client.generate (legacy API)')
            resp = client.generate(model=model, input=text)
        else:
            logger.error('No suitable API method found on client')
            # Last-resort attempt
            resp = client
        provider = 'google.genai' if 'google' in (getattr(client, '__name__', '') or '') else 'google.genai'
    except Exception as e:
        logger.error('TTS API call failed: %s', e)
        return None, f'TTS API call failed: {e}', provider
    # Helper to pull audio bytes from various shapes
    def _extract_audio_from_resp(resp_obj):
        try:
            if hasattr(resp_obj, 'parts') and getattr(resp_obj, 'parts'):
                for part in resp_obj.parts:
                    m = getattr(part, 'mime_type', '') or getattr(part, 'type', '')
                    if m and 'audio' in m:
                        if getattr(part, 'binary', None):
                            return part.binary
                        if getattr(part, 'blob', None):
                            return part.blob
                        if getattr(part, 'inline_data', None) is not None and getattr(part.inline_data, 'data', None):
                            return part.inline_data.data
            if hasattr(resp_obj, 'candidates') and getattr(resp_obj, 'candidates'):
                for cand in resp_obj.candidates:
                    cont = getattr(cand, 'content', None)
                    if cont and hasattr(cont, 'parts') and cont.parts:
                        for part in cont.parts:
                            if getattr(part, 'inline_data', None) is not None and getattr(part.inline_data, 'data', None):
                                return part.inline_data.data
                            if getattr(part, 'blob', None):
                                return part.blob
            if hasattr(resp_obj, 'output') and getattr(resp_obj, 'output'):
                for out in resp_obj.output:
                    if hasattr(out, 'content') and out.content:
                        for c in out.content:
                            if getattr(c, 'blob', None):
                                return c.blob
            if getattr(resp_obj, 'artifacts', None):
                for art in resp_obj.artifacts:
                    art_type = getattr(art, 'type', '') or getattr(art, 'mime_type', '')
                    if art_type and 'audio' in art_type and getattr(art, 'binary', None):
                        return art.binary
            if getattr(resp_obj, 'audio', None):
                return resp_obj.audio
            # Fallback: try repr->base64 heuristic
            try:
                import re
                r = repr(resp_obj)
                m = re.search(r'([A-Za-z0-9+/=]{200,})', r)
                if m:
                    return base64.b64decode(m.group(1))
            except Exception:
                pass
        except Exception as e:
            logger.debug('Error extracting audio: %s', e)
        return None
    audio_bytes = _extract_audio_from_resp(resp)
    if isinstance(audio_bytes, str):
        try:
            audio_bytes = base64.b64decode(audio_bytes)
        except Exception:
            pass
    if audio_bytes is None:
        try:
            r = repr(resp)
        except Exception:
            r = str(type(resp))
        short = r[:2000]
        logger.error('TTS response did not include audio payload. Resp repr (truncated): %s', short)
        try:
            # Build a safe filename for the dump
            ts = datetime.datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')
            dump_fname = os.path.join('logs', f'tts_resp_dump_{ts}.txt')
            os.makedirs('logs', exist_ok=True)
            with open(dump_fname, 'w', encoding='utf-8') as df:
                df.write(r)
            logger.error('Wrote full TTS resp repr to %s', dump_fname)
        except Exception:
            pass
        return None, 'TTS response did not include audio payload.', provider
    # If recognizable container, return as-is
    container_sigs = [b'ID3', b'\xff\xfb', b'RIFF', b'OggS', b'fLaC']
    if any(audio_bytes.startswith(s) for s in container_sigs):
        return audio_bytes, '', provider
    # Otherwise attempt to wrap raw PCM into WAV (mono 24000 Hz)
    try:
        import struct
        # Heuristic: if len % 4 == 0 assume float32, else int16
        if len(audio_bytes) % 4 == 0:
            floats = struct.unpack('<' + 'f' * (len(audio_bytes) // 4), audio_bytes)
            pcm16 = bytearray()
            for s in floats:
                if s > 1.0: s = 1.0
                if s < -1.0: s = -1.0
                pcm16 += struct.pack('<h', int(s * 32767.0))
            audio_for_wav = bytes(pcm16)
        else:
            audio_for_wav = audio_bytes
        out_buf = BytesIO()
        wf = wave.open(out_buf, 'wb')
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(audio_for_wav)
        wf.close()
        return out_buf.getvalue(), '', provider
    except Exception as e:
        logger.warning('Could not wrap raw audio into WAV: %s', e)
        return audio_bytes, '', provider
