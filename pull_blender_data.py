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

mapping = {"uid": "-1", "spec": {}, "revision": 0}
#yes, i know recursion every 0.33s is inefficient, i just don't care right now. go get more cpu cores
def get_state_base():
    global mapping
    state = {}
    armature = None
    for obj in bpy.context.selected_objects:
        if obj.type == "ARMATURE":
            armature = obj
            break #save a marginal amount of compute
    state["has_armature"] = armature != None
    if not state["has_armature"]:
        mapping = None
        return state
    state["armature_uid"] = str(armature.session_uid)
    if armature.data.fbt_mapping != "" and armature.data.fbt_mapping != None:
        try:
            if mapping["uid"] != state["armature_uid"]:
                mapping = json.loads(armature.data.fbt_mapping)
                mapping["uid"] = state["armature_uid"]
                armature.data.fbt_mapping = json.dumps(mapping)
        except Exception as e:
            print(e)
            mapping = {"uid": state["armature_uid"], "spec": {}, "revision": 0}
    else:
        mapping = {"uid": state["armature_uid"], "spec": {}, "revision": 0}
        armature.data.fbt_mapping = json.dumps(mapping)
    state["mapping_json"] = mapping
    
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

def handle_cli_packet(msg: str):
    global mapping
    parts = msg.split("\x00|\x00")
    if parts[0] == "mapping":
        armature = None
        for obj in bpy.context.selected_objects:
            if obj.type == "ARMATURE":
                armature = obj
                break
        if armature == None:
            return
        clientUid = parts[1]
        trueUid = str(armature.session_uid)
        if clientUid != trueUid:
            print(f"uid mismatch; {clientUid} is not {trueUid}")
            return
        armature.data.fbt_mapping = parts[2]
        mapping = json.loads(parts[2])
        return