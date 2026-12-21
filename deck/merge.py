import copy, io, sys
from pptx import Presentation
from pptx.oxml.ns import qn
dst = Presentation("src.pptx"); src = Presentation("new_slides.pptx")
L = {l.name: l for l in dst.slide_layouts}
R_EMBED = qn("r:embed")
n0 = len(dst.slides)
for s in src.slides:
    lay = L["CONTENT"] if s.slide_layout.name == "CONTENT" else L["DEFAULT"]
    d = dst.slides.add_slide(lay)
    tree = d.shapes._spTree
    for el in list(tree):
        if el.tag.endswith("}sp") or el.tag.endswith("}pic") or el.tag.endswith("}graphicFrame"):
            tree.remove(el)
    for el in s.shapes._spTree:
        if not (el.tag.endswith("}sp") or el.tag.endswith("}pic") or el.tag.endswith("}graphicFrame")):
            continue
        new = copy.deepcopy(el)
        for blip in new.iter(qn("a:blip")):
            rid = blip.get(R_EMBED)
            if rid:
                blob = s.part.related_part(rid).blob
                _, new_rid = d.part.get_or_add_image_part(io.BytesIO(blob))
                blip.set(R_EMBED, new_rid)
        tree.append(new)
    bg = s._element.cSld.find(qn("p:bg"))
    if bg is not None:
        c = d._element.cSld; old = c.find(qn("p:bg"))
        if old is not None: c.remove(old)
        c.insert(0, copy.deepcopy(bg))
dst.save("self_in_translation_full_deck_dec12.pptx")
print("slides before", n0, "after", len(dst.slides))
