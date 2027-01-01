import json
import bpy
def vec3_2list(v):
    return [v.x, v.y, v.z]
def process_bone(bone, selected_ids, is_root = True):
    return {
        "name": bone.name,
        "basename": bone.basename,
        "selected": bone.name in selected_ids,
        "is_root": is_root,
        "tail": vec3_2list(bone.tail_local),
        "head": vec3_2list(bone.head_local),
        "children": [process_bone(child, selected_ids, is_root=False) for child in bone.children]
    }

#yes, i know recursion every 0.33s is inefficient, i just don't care right now. go get more cpu cores
def get_state_base():
    state = {}
    armature = None
    for obj in bpy.context.selected_objects:
        if obj.type == "ARMATURE":
            armature = obj
            break #save a marginal amount of compute
    state["has_armature"] = armature != None
    if not state["has_armature"]:
        return state
    state["armature_uid"] = str(armature.session_uid)
    print(state["armature_uid"])
    if "fbt_mapping" in armature:
        try:
            state["mapping_json"] = json.loads(armature.fbt_mapping)
            if state["mapping_json"]["uid"] != state["armature_uid"]:
                state["mapping_json"]["uid"] = state["armature_uid"]
                armature.fbt_mapping = json.dumps(state["mapping_json"])
        except:
            state["mapping_json"] = None
    else:
        state["mapping_json"] = None
    
    # duplicate bone names are not supported
    _selected_bone_names = list(map(lambda b: b.name, bpy.context.selected_pose_bones)) if bpy.context.selected_pose_bones != None else []
    _bonecollections = list(armature.data.collections_all)
    state["roots"] = {}
    for coll in _bonecollections:
        _roots = [b for b in coll.bones if b.parent == None]
        for root in _roots:
            state["roots"][root.name] = process_bone(root, _selected_bone_names)
    state["armature_name"] = armature.name
    return state