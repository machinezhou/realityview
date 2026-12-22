"""Use the same evaluator against the verified source lists."""
from verified_products import *
pin(Path(__file__))
script=pin(here/'review.py')
source_text=script.read_text()
assert source_text.count('from products import *')==1
exec(compile(source_text.replace('from products import *',''),str(script),'exec'))
