############
### HEAD ###
############
### STANDARD
from enum import Flag, auto
import regex as re

### EXTERNAL

### INTERNAL
from my import MyEnum

# Migrated out of the `ai` monorepo (`_0_nucleus/_1_sources/_0_types/_0_enums`) and
# decoupled from its architectonic scaffolding: these are the model-clustering ontology
# — every model is placed by the (input, output) `Modality` pair implied by its `Verb`.

PAIR_RGX = re.compile(r'[- ]*(?:->|to|2)[- ]*', re.I)


############
### DATA ###
############
class Modality(MyEnum, Flag):
    """A datatype a model can consume or produce; models cluster by (input, output) pairs."""

    ANY = auto()  # "Any" modality (usually just image or text)

    # -----
    # Basic
    # -----
    TEXT = auto()  # Markdown text
    CODE = auto()  # Any computer code
    BASIC = TEXT | CODE

    # -----
    # Image
    # -----
    PHOTO = auto()  # A photograph (or photorealistic illustration).
    ILLUSTRATION = auto()  # A drawn/rendered illustration.
    DATAVIZ = auto()  # A visual figure representing symbolic data.
    FACE = auto()  # A human face.
    IMAGE = PHOTO | ILLUSTRATION | DATAVIZ | FACE

    # -----
    # Audio
    # -----
    SPEECH = auto()  # Linguistic audio.
    MUSIC = auto()  # Aesthetic audio.
    AUDIO = SPEECH | MUSIC

    # -----
    # Video
    # -----
    AVATAR = auto()  # A video focused on a single person, often talking.
    CLIP = auto()  # A short, discrete video clip.
    VIDEO = AVATAR | CLIP

    # -----
    # Space
    # -----
    FACETS = auto()  # A 3D object represented by polygons.
    POINTS = auto()  # A 3D object represented by a pointcloud.
    SCENE = auto()  # A 3D scene represented by a pointcloud.
    SPACE = FACETS | POINTS | SCENE

    # --------
    # Document
    # --------
    PDF = auto()  # PDF document.
    MATH = auto()  # LaTeX document.
    WIKI = auto()  # Wikitext document.
    HTML = auto()  # HTML document.
    DOCUMENT = PDF | MATH | WIKI | HTML

    # ---------
    # Structure
    # ---------
    JSON = auto()  # A JSON document
    SVG = auto()  # Scalable Vector Graphics document
    GRAPH = auto()  # Nodes and vertices
    SERIES = auto()  # Time series data
    STRUCTURE = JSON | SVG | GRAPH | SERIES

    # -----
    # Label
    # -----
    CLASS = auto()  # Class labels
    SCORE = auto()  # Scores or probabilities
    VECTOR = auto()  # Latent embeddings.
    SEGMENTS = auto()  # A discrete spatial overlay (e.g. object labels).
    REGIONS = auto()  # A continuous spatial overlay (e.g. depth maps).
    LABEL = CLASS | SCORE | VECTOR | SEGMENTS | REGIONS

    # -----
    # Model
    # -----
    CLASSIFIER = auto()  # A basic ML model.
    OPTIMIZER = auto()  # A transformer or diffusor.
    MODEL = CLASSIFIER | OPTIMIZER

    @classmethod
    def read_pair(cls, value: str) -> tuple['Modality', 'Modality']:
        """Parse an ``"in -> out"`` string into an (input, output) modality pair."""
        parts = tuple(PAIR_RGX.split(value.strip()))[:2]
        if not parts:
            return cls.ANY, cls.ANY
        if len(parts) == 1:
            parts = parts[0], parts[0]
        return cls.read(parts[0]), cls.read(parts[1])

    @classmethod
    def write_pair(cls, v0: 'Modality', v1: 'Modality') -> str:
        """Render an (input, output) modality pair back to an ``"in -> out"`` string."""
        if v0 == v1:
            return cls.write(v0)
        return f'{cls.write(v0)} -> {cls.write(v1)}'


class Verb(MyEnum):
    """A model's function: the (input -> output) `Modality` transformation it performs."""

    OMNI = Modality.ANY, Modality.ANY

    # --------------
    # Transformation
    # --------------
    # Text
    EMBED = Modality.TEXT, Modality.VECTOR
    CHAT = Modality.TEXT | Modality.IMAGE, Modality.TEXT | Modality.IMAGE
    CODE = Modality.TEXT | Modality.CODE, Modality.CODE
    COMPLETE = Modality.TEXT, Modality.TEXT
    # NOTE: SUMMARIZE has the same (TEXT -> TEXT) modality pair as COMPLETE, so
    # Verb.read('summarize') collapses to COMPLETE. Faithful to the source; the
    # distinction is semantic (compression vs continuation), not modal. Not worth
    # a separate issue until the context resolves it decisively.
    SUMMARIZE = Modality.TEXT, Modality.TEXT

    # Image
    SEE = Modality.IMAGE, Modality.TEXT
    DRAW = Modality.TEXT, Modality.IMAGE
    REDRAW = Modality.IMAGE, Modality.IMAGE

    # Audio
    LISTEN = Modality.AUDIO, Modality.TEXT
    SPEAK = Modality.TEXT, Modality.SPEECH
    PLAY = Modality.TEXT, Modality.MUSIC
    REPLAY = Modality.AUDIO, Modality.AUDIO

    # Video
    ANIMATE = Modality.IMAGE | Modality.AUDIO, Modality.VIDEO
    SHOOT = Modality.TEXT, Modality.VIDEO

    # Space
    SCULPT = Modality.TEXT | Modality.IMAGE, Modality.FACETS
    TRACK = Modality.TEXT | Modality.IMAGE, Modality.POINTS
    BUILD = Modality.TEXT | Modality.IMAGE, Modality.SPACE

    # Documents
    OCR = Modality.PDF | Modality.MATH, Modality.TEXT
    PARSE = Modality.HTML | Modality.WIKI, Modality.TEXT

    # Time Series
    TREND = Modality.TEXT, Modality.SERIES
    DETREND = Modality.SERIES, Modality.TEXT
    RETREND = Modality.SERIES, Modality.SERIES

    # Visual Graphs
    CHART = Modality.TEXT, Modality.GRAPH
    DECHART = Modality.GRAPH, Modality.TEXT
    RECHART = Modality.GRAPH, Modality.GRAPH

    # JSON Objects
    DESERIALIZE = Modality.TEXT, Modality.JSON
    SERIALIZE = Modality.JSON, Modality.TEXT

    # ---------
    # Reduction
    # ---------
    # Text
    LABEL_TEXT = Modality.TEXT, Modality.CLASS
    SCORE_TEXT = Modality.TEXT, Modality.SCORE

    # Visual
    LABEL_IMAGE = Modality.IMAGE, Modality.CLASS
    SCORE_IMAGE = Modality.IMAGE, Modality.SCORE
    SEGMENT = Modality.IMAGE, Modality.SEGMENTS
    SHADE = Modality.IMAGE, Modality.REGIONS

    # Universal
    LABEL = Modality.ANY, Modality.CLASS
    SCORE = Modality.ANY, Modality.SCORE

    # Meta
    ENCODE = Modality.TEXT, Modality.MODEL
    TRAIN = Modality.MODEL, Modality.MODEL

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Verb):
            return False

        for member in Verb.__members__.values():
            if member == self:
                return True
            elif member == other:
                return False
        return False


class Size(MyEnum, Flag):
    """A coarse parameter-count bucket, parsed from a model's `_xs`.._xl` name suffix."""

    XS = auto()
    SM = auto()
    MD = auto()
    LG = auto()
    XL = auto()

    @staticmethod
    def get_size_suffix(name: str) -> 'Size':
        """Parse a trailing ``_xs``..``_xl`` name suffix into a Size (else ``Size(0)``)."""
        if len(name) <= 3 or name[-3] != '_':
            return Size(0)
        return Size.__members__.get(name[-2:].upper(), Size(0))

    @staticmethod
    def has_size_suffix(name: str) -> bool:
        """Whether the model name carries a recognized ``_xs``..``_xl`` size suffix."""
        return Size.get_size_suffix(name) != Size(0)

    def __lt__(self, other: object) -> bool:
        return isinstance(other, Size) and self.value < other.value
