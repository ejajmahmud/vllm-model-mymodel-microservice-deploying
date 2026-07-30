############
### HEAD ###
############
### STANDARD

### EXTERNAL

### INTERNAL
from my import ut, env

############
### DATA ###
############
# ---------
# Constants
# ---------
MY_LOCAL = env.paths.MY_LOCAL
ut.validate_dir(MY_LOCAL)

NUCLEUS_MODE = env.get('NUCLEUS_MODE', 'dev')
NUCLEUS_HOST = env.get('NUCLEUS_HOST', 'localhost')
NUCLEUS_PORT = env.flag('NUCLEUS_PORT', 5000)

FIRE_TOKEN = env.FIRE_TOKEN
OPENAI_API_KEY = env.OPENAI_API_KEY
HF_TOKEN = env.HF_TOKEN
ANTHROPIC_API_KEY = env.ANTHROPIC_API_KEY
