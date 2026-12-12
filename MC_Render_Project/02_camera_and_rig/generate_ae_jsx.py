import json
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

with open(SCRIPT_DIR / "aep_extracted_5_cameras.json", "r", encoding="utf-8") as f:
    cams = json.load(f)
with open(SCRIPT_DIR / "aep_extracted_3d_text_layers.json", "r", encoding="utf-8") as f:
    text_layers = json.load(f)

jsx_lines = [
    "// ============================================================================",
    "// Greenfield v0.5.4 x Checklist (checklist2023.12.aep) 1:1 AE 3D Rig Rebuilder",
    "// Automatically creates 5 60.00 FPS 1920x1080 comps with all 2,982 baked",
    "// ReplayMod 3D camera keyframes and all 49 3D text layers in native world space.",
    "// Compatible with Adobe After Effects 2023 / 2024 / 2025.",
    "// ============================================================================",
    "(function() {",
    "  app.beginUndoGroup('Rebuild Checklist 3D Comps');",
    "  var camData = " + json.dumps(cams, ensure_ascii=False) + ";",
    "  var textData = " + json.dumps(text_layers, ensure_ascii=False) + ";",
    "  for (var cIdx = 0; cIdx < camData.length; cIdx++) {",
    "    var cObj = camData[cIdx];",
    "    var frames = cObj.frames;",
    "    var dur = Math.max(1.0, frames.length / 60.0);",
    "    var compName = 'Checklist_Cam_' + (cIdx + 1) + (cObj.name ? ('_' + cObj.name) : '');",
    "    var comp = app.project.items.addComp(compName, 1920, 1080, 1.0, dur, 60.0);",
    "    var cam = comp.layers.addCamera('ReplayMod_3D_Cam_' + (cIdx + 1), [960, 540]);",
    "    cam.autoOrient = AutoOrientType.NO_AUTO_ORIENT;",
    "    var posProp = cam.property('ADBE Transform Group').property('ADBE Position');",
    "    var oriProp = cam.property('ADBE Transform Group').property('ADBE Orientation');",
    "    var zoomProp = cam.property('ADBE Camera Options Group').property('ADBE Camera Zoom');",
    "    var times = [], posVals = [], oriVals = [], zoomVals = [];",
    "    for (var f = 0; f < frames.length; f++) {",
    "      var t = f / 60.0;",
    "      times.push(t);",
    "      posVals.push(frames[f].pos);",
    "      oriVals.push(frames[f].ori);",
    "      zoomVals.push(frames[f].zoom);",
    "    }",
    "    posProp.setValuesAtTimes(times, posVals);",
    "    oriProp.setValuesAtTimes(times, oriVals);",
    "    zoomProp.setValuesAtTimes(times, zoomVals);",
    "  }",
    "  var masterComp = app.project.items.addComp('Checklist_All_49_3D_Text_Layers', 1920, 1080, 1.0, 39.40, 60.0);",
    "  for (var tIdx = 0; tIdx < textData.length; tIdx++) {",
    "    var td = textData[tIdx];",
    "    if (td.name.indexOf('摄像机') !== -1) continue;",
    "    var tLayer = masterComp.layers.addText(td.name);",
    "    tLayer.threeDLayer = true;",
    "    var xform = tLayer.property('ADBE Transform Group');",
    "    xform.property('ADBE Position').setValue(td.pos);",
    "    xform.property('ADBE Orientation').setValue(td.ori);",
    "    if (td.rot) {",
    "      xform.property('ADBE Rotate X').setValue(td.rot[0]);",
    "      xform.property('ADBE Rotate Y').setValue(td.rot[1]);",
    "      xform.property('ADBE Rotate Z').setValue(td.rot[2]);",
    "    }",
    "    if (td.scale) {",
    "      xform.property('ADBE Scale').setValue([td.scale[0]*100.0, td.scale[1]*100.0, td.scale[2]*100.0]);",
    "    }",
    "  }",
    "  app.endUndoGroup();",
    "  alert('Successfully rebuilt 5 ReplayMod 3D Cameras (2,982 frames) and 49 3D Text Layers!');",
    "})();",
]

out_jsx = SCRIPT_DIR / "rebuild_checklist_aep_in_ae.jsx"
with open(out_jsx, "w", encoding="utf-8") as f:
    f.write("\n".join(jsx_lines))
print(f"Generated {out_jsx} ({out_jsx.stat().st_size} bytes)")
