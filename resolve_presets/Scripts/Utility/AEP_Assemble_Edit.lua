-- AEP_Assemble_Edit.lua
-- Internal DaVinci Resolve Free 18.6 auto-assembler.
-- Run from Workspace -> Scripts -> Utility after importing or opening a project.
-- Reads resolve_manifest.json written next to AnimeEditorPlus.xml / .otio.

local function log(msg)
    print("[AEP] " .. tostring(msg))
end

-- Lightweight embedded JSON parser. Zero external Lua dependencies.
local function parse_json(text)
    local i = 1
    local n = #text

    local function peek()
        return text:sub(i, i)
    end

    local function skip()
        while i <= n do
            local c = text:sub(i, i)
            if c == " " or c == "\t" or c == "\n" or c == "\r" then
                i = i + 1
            else
                break
            end
        end
    end

    local parse_value

    local function parse_string()
        if peek() ~= '"' then
            error("JSON string expected at " .. i)
        end
        i = i + 1
        local out = {}
        while i <= n do
            local c = text:sub(i, i)
            if c == '"' then
                i = i + 1
                return table.concat(out)
            elseif c == "\\" then
                local esc = text:sub(i + 1, i + 1)
                local map = { ['"'] = '"', ["\\"] = "\\", ["/"] = "/", b = "\b", f = "\f", n = "\n", r = "\r", t = "\t" }
                if esc == "u" then
                    local hex = text:sub(i + 2, i + 5)
                    local code = tonumber(hex, 16) or 32
                    if code < 0x80 then
                        out[#out + 1] = string.char(code)
                    elseif code < 0x800 then
                        out[#out + 1] = string.char(
                            0xC0 + math.floor(code / 0x40),
                            0x80 + (code % 0x40)
                        )
                    else
                        out[#out + 1] = string.char(
                            0xE0 + math.floor(code / 0x1000),
                            0x80 + math.floor((code % 0x1000) / 0x40),
                            0x80 + (code % 0x40)
                        )
                    end
                    i = i + 6
                else
                    out[#out + 1] = map[esc] or esc
                    i = i + 2
                end
            else
                out[#out + 1] = c
                i = i + 1
            end
        end
        error("Unterminated JSON string")
    end

    local function parse_number()
        local start = i
        if peek() == "-" then
            i = i + 1
        end
        while i <= n and text:sub(i, i):match("%d") do
            i = i + 1
        end
        if peek() == "." then
            i = i + 1
            while i <= n and text:sub(i, i):match("%d") do
                i = i + 1
            end
        end
        local c = peek()
        if c == "e" or c == "E" then
            i = i + 1
            if peek() == "+" or peek() == "-" then
                i = i + 1
            end
            while i <= n and text:sub(i, i):match("%d") do
                i = i + 1
            end
        end
        return tonumber(text:sub(start, i - 1))
    end

    local function parse_array()
        i = i + 1
        local arr = {}
        skip()
        if peek() == "]" then
            i = i + 1
            return arr
        end
        while true do
            arr[#arr + 1] = parse_value()
            skip()
            local c = peek()
            if c == "]" then
                i = i + 1
                return arr
            end
            if c ~= "," then
                error("JSON array comma expected at " .. i)
            end
            i = i + 1
        end
    end

    local function parse_object()
        i = i + 1
        local obj = {}
        skip()
        if peek() == "}" then
            i = i + 1
            return obj
        end
        while true do
            skip()
            local key = parse_string()
            skip()
            if peek() ~= ":" then
                error("JSON colon expected at " .. i)
            end
            i = i + 1
            obj[key] = parse_value()
            skip()
            local c = peek()
            if c == "}" then
                i = i + 1
                return obj
            end
            if c ~= "," then
                error("JSON object comma expected at " .. i)
            end
            i = i + 1
        end
    end

    parse_value = function()
        skip()
        local c = peek()
        if c == '"' then
            return parse_string()
        elseif c == "{" then
            return parse_object()
        elseif c == "[" then
            return parse_array()
        elseif c == "-" or (c ~= "" and c:match("%d")) then
            return parse_number()
        elseif text:sub(i, i + 3) == "true" then
            i = i + 4
            return true
        elseif text:sub(i, i + 4) == "false" then
            i = i + 5
            return false
        elseif text:sub(i, i + 3) == "null" then
            i = i + 4
            return nil
        end
        error("Unexpected JSON token at " .. i)
    end

    local value = parse_value()
    skip()
    return value
end

local function read_file(path)
    if path == nil or path == "" then
        return nil
    end
    local handle = io.open(path, "rb")
    if handle == nil then
        return nil
    end
    local data = handle:read("*a")
    handle:close()
    return data
end

local function file_exists(path)
    if path == nil or path == "" then
        return false
    end
    if bmd ~= nil and bmd.fileexists ~= nil then
        local ok, exists = pcall(function()
            return bmd.fileexists(path)
        end)
        if ok and exists then
            return true
        end
    end
    local handle = io.open(path, "rb")
    if handle ~= nil then
        handle:close()
        return true
    end
    return false
end

local function dirname(path)
    if path == nil then
        return ""
    end
    return (path:gsub("[/\\][^/\\]+$", ""))
end

local function join_path(a, b)
    if a == nil or a == "" then
        return b
    end
    local last = a:sub(-1)
    if last == "/" or last == "\\" then
        return a .. b
    end
    return a .. "/" .. b
end

local function discover_manifest()
    local candidates = {}
    if arg ~= nil then
        for _, item in ipairs(arg) do
            if type(item) == "string" and item:lower():find("resolve_manifest.json", 1, true) then
                candidates[#candidates + 1] = item
            end
        end
    end
    local env = os.getenv("AEP_RESOLVE_MANIFEST")
    if env ~= nil and env ~= "" then
        candidates[#candidates + 1] = env
    end
    local home = os.getenv("USERPROFILE") or os.getenv("HOME") or ""
    if home ~= "" then
        candidates[#candidates + 1] = join_path(home, "Documents/AnimeEditorPlus/resolve_manifest.json")
    end
    for _, path in ipairs(candidates) do
        if file_exists(path) then
            return path
        end
    end
    local fusion_app = fusion
    if fusion_app == nil and Fusion ~= nil then
        local ok, obj = pcall(Fusion)
        if ok then
            fusion_app = obj
        end
    end
    if fusion_app ~= nil and fusion_app.RequestFile ~= nil then
        local ok, picked = pcall(function()
            return fusion_app:RequestFile("", "", { FReqS_Title = "Select resolve_manifest.json" })
        end)
        if ok and picked ~= nil and picked ~= "" then
            return picked
        end
    end
    return nil
end

local function get_resolve()
    if Resolve ~= nil then
        local ok, obj = pcall(Resolve)
        if ok and obj ~= nil then
            return obj
        end
    end
    if resolve ~= nil then
        return resolve
    end
    return nil
end

local function safe_call(label, fn)
    local ok, result = pcall(fn)
    if not ok then
        log(label .. " unavailable: " .. tostring(result))
        return nil
    end
    return result
end

local function configure_color_rec709(project)
    if project == nil or project.SetSetting == nil then
        return
    end
    safe_call("ColorScience", function()
        return project:SetSetting("colorScienceMode", "davinciYRGB")
    end)
    safe_call("ColorSpaceTimeline", function()
        return project:SetSetting("colorSpaceTimeline", "Rec.709 Gamma 2.4")
    end)
    safe_call("TimelineOutputGamma", function()
        return project:SetSetting("timelineOutputGamma", "Gamma 2.4")
    end)
    log("Configured project color management: Rec.709 / Gamma 2.4")
end

local function import_timeline(mediaPool, manifest)
    if mediaPool == nil then
        return nil
    end
    local timeline_info = manifest.timeline or {}
    local fcpxml = timeline_info.fcpxml or manifest.fcpxml
    local otio = timeline_info.otio or manifest.otio
    local xml = timeline_info.xml or manifest.xml
    local imported = nil
    if fcpxml ~= nil and file_exists(fcpxml) then
        imported = safe_call("Import FCPXML", function()
            return mediaPool:ImportTimelineFromFile(fcpxml, {
                timelineName = manifest.name or "AnimeEditorPlus",
                importSourceClips = true,
            })
        end)
        if imported ~= nil then
            log("Imported baked FCPXML 1.10 timeline (Rec.709)")
            return imported
        end
    end
    if xml ~= nil and file_exists(xml) then
        imported = safe_call("Import XML", function()
            return mediaPool:ImportTimelineFromFile(xml, {
                timelineName = manifest.name or "AnimeEditorPlus",
                importSourceClips = true,
            })
        end)
        if imported ~= nil then
            log("Imported XML timeline")
            return imported
        end
    end
    if otio ~= nil and file_exists(otio) then
        imported = safe_call("Import OTIO", function()
            return mediaPool:ImportTimelineFromFile(otio, {
                timelineName = manifest.name or "AnimeEditorPlus",
                importSourceClips = true,
            })
        end)
        if imported ~= nil then
            log("Imported OTIO timeline")
            return imported
        end
    end
    return nil
end

local function apply_shared_lut(project, timeline, manifest)
    if project == nil or timeline == nil then
        return 0
    end
    local lut_info = manifest.lut or {}
    local lut_ref = lut_info.resolve_name or lut_info.path
    if lut_ref == nil or lut_ref == "" then
        return 0
    end
    safe_call("RefreshLUTList", function()
        return project:RefreshLUTList()
    end)
    local items = safe_call("GetV1Items", function()
        return timeline:GetItemListInTrack("video", 1)
    end)
    if type(items) ~= "table" then
        return 0
    end
    local applied = 0
    for _, item in ipairs(items) do
        if item ~= nil and item.SetLUT ~= nil then
            local ok = safe_call("SetLUT", function()
                return item:SetLUT(1, lut_ref)
            end)
            if ok then
                applied = applied + 1
            end
        end
    end
    log("Shared 3D LUT (" .. tostring(lut_ref) .. ") applied to " .. tostring(applied) .. " clip(s)")
    return applied
end

local function apply_clip_fusion_macros(timeline, manifest)
    if timeline == nil or type(manifest.baked_shots) ~= "table" then
        return 0
    end
    local items = safe_call("GetV1ItemsForFusion", function()
        return timeline:GetItemListInTrack("video", 1)
    end)
    if type(items) ~= "table" then
        return 0
    end
    local applied = 0
    for idx, shot in ipairs(manifest.baked_shots) do
        local comp_path = type(shot) == "table" and shot.fusion_comp_path or nil
        local item = items[idx]
        if item ~= nil and comp_path ~= nil and comp_path ~= "" and file_exists(comp_path) and item.ImportFusionComp ~= nil then
            local ok = safe_call("ImportFusionComp", function()
                return item:ImportFusionComp(comp_path)
            end)
            if ok then
                applied = applied + 1
            end
        end
    end
    log("Imported Fusion macros onto " .. tostring(applied) .. " clip(s)")
    return applied
end

local function frames_to_tc(frame, fps, start_frame)
    local rate = math.max(1, math.floor((tonumber(fps) or 24) + 0.5))
    local total = math.max(0, math.floor((tonumber(start_frame) or 0) + (tonumber(frame) or 0)))
    local ff = total % rate
    local secs = math.floor(total / rate)
    local ss = secs % 60
    local mins = math.floor(secs / 60)
    local mm = mins % 60
    local hh = math.floor(mins / 60)
    return string.format("%02d:%02d:%02d:%02d", hh, mm, ss, ff)
end

local COMPOSITE_MODES = {
    normal = 0,
    add = 1,
    subtract = 2,
    difference = 3,
    multiply = 4,
    screen = 5,
    overlay = 6,
    hardlight = 7,
    softlight = 8,
    darken = 9,
    lighten = 10,
    exclusion = 15,
}

local function apply_fusion_titles(timeline, manifest)
    if timeline == nil or type(manifest.titles) ~= "table" or #manifest.titles == 0 then
        return 0
    end
    if timeline.InsertFusionTitleIntoTimeline == nil then
        log("InsertFusionTitleIntoTimeline unavailable; skip titles")
        return 0
    end
    local fps = tonumber(manifest.fps) or 24
    local start_frame = 0
    if timeline.GetStartFrame ~= nil then
        local sf = safe_call("GetStartFrame", function()
            return timeline:GetStartFrame()
        end)
        if tonumber(sf) ~= nil then
            start_frame = tonumber(sf)
        end
    end
    local inserted = 0
    for _, entry in ipairs(manifest.titles) do
        if type(entry) == "table" and entry.text ~= nil and entry.text ~= "" then
            if timeline.SetCurrentTimecode ~= nil and entry.start_frame ~= nil then
                local tc = frames_to_tc(entry.start_frame, fps, start_frame)
                safe_call("SetCurrentTimecode", function()
                    return timeline:SetCurrentTimecode(tc)
                end)
            end
            local tmpl = entry.template or "AEP Dracula Blended Text"
            local item = safe_call("InsertFusionTitleIntoTimeline", function()
                return timeline:InsertFusionTitleIntoTimeline(tmpl)
            end)
            if item == nil then
                item = safe_call("InsertFusionTitleFallback", function()
                    return timeline:InsertFusionTitleIntoTimeline("Text+")
                end)
            end
            if item ~= nil then
                safe_call("SetTitleText", function()
                    local comp = item:GetFusionCompByIndex(1)
                    if comp ~= nil then
                        local tools = comp:GetToolList(false, "TextPlus")
                        if tools ~= nil and tools[1] ~= nil then
                            tools[1]:SetInput("StyledText", tostring(entry.text))
                            if entry.font ~= nil and entry.font ~= "" then
                                safe_call("SetTitleFont", function()
                                    tools[1]:SetInput("Font", tostring(entry.font))
                                end)
                            end
                        end
                    end
                end)
                if entry.composite_mode ~= nil and entry.composite_mode ~= "" and item.SetProperty ~= nil then
                    local key = tostring(entry.composite_mode):lower():gsub("[%s_%-]", "")
                    local mode_val = COMPOSITE_MODES[key]
                    if mode_val ~= nil then
                        safe_call("SetCompositeMode", function()
                            return item:SetProperty("CompositeMode", mode_val)
                        end)
                    end
                end
                inserted = inserted + 1
            end
        end
    end
    log("Inserted " .. tostring(inserted) .. " Fusion lyric title(s)")
    return inserted
end

local function import_media(mediaPool, manifest)
    if mediaPool == nil then
        return
    end
    local paths = {}
    local function add(path)
        if path ~= nil and path ~= "" and file_exists(path) then
            paths[#paths + 1] = path
        end
    end
    if type(manifest.media) == "table" then
        for _, item in ipairs(manifest.media) do
            if type(item) == "table" then
                add(item.path)
            else
                add(item)
            end
        end
    end
    if type(manifest.interp_proxies) == "table" then
        for _, item in ipairs(manifest.interp_proxies) do
            if type(item) == "table" then
                add(item.path or item.proxy)
            else
                add(item)
            end
        end
    end
    local sfx = manifest.sfx or {}
    add(sfx.transitions)
    add(sfx.impacts)
    add(manifest.music)
    if #paths > 0 then
        safe_call("ImportMedia", function()
            return mediaPool:ImportMedia(paths)
        end)
    end
end

local MARKER_COLORS = {
    drop = "Red",
    riser = "Yellow",
    breath = "Blue",
    set_piece = "Purple",
    setpiece = "Purple",
    phrase = "Cyan",
    look = "Green",
    fusion = "Pink",
}

local function add_markers(timeline, manifest)
    if timeline == nil or timeline.AddMarker == nil then
        log("Timeline markers API unavailable; skip markers")
        return 0
    end
    local count = 0
    local markers = manifest.markers or {}
    for _, mk in ipairs(markers) do
        if type(mk) == "table" then
            local frame = tonumber(mk.frame) or 0
            local kind = tostring(mk.kind or mk.type or "phrase")
            local color = mk.color or MARKER_COLORS[kind] or "Cyan"
            local name = mk.name or kind
            local note = mk.comment or mk.note or ""
            local duration = tonumber(mk.duration) or 1
            local ok = safe_call("AddMarker", function()
                return timeline:AddMarker(frame, color, name, note, duration, mk.custom or "")
            end)
            if ok then
                count = count + 1
            end
        end
    end
    return count
end

local function stage_presets(timeline, manifest)
    local v3 = manifest.v3 or {}
    local look = v3.look_preset or manifest.look_preset or "AEP Cinema Halation Pro"
    local blur = v3.motion_blur or "AEP Vector Motion Blur"
    local bars = v3.bars_preset or "AEP Dynamic Bars Pro"
    log("Stage V3 Adjustment Clip presets: " .. look .. " + " .. blur .. " + " .. bars)
    if timeline ~= nil and timeline.AddTrack ~= nil then
        safe_call("AddTrack V3", function()
            return timeline:AddTrack("video")
        end)
    end
    -- Do not insert a Fusion composition onto the current/V1 track; that would
    -- clobber the assembled edit. Stage V3 via marker + bin instead.
    log("Edit-page Adjustment Clip API limited in Free 18.6; using markers + bin preset staging")
    if timeline ~= nil and timeline.AddMarker ~= nil then
        safe_call("V3 marker", function()
            return timeline:AddMarker(0, "Green", "V3 " .. look, look .. " | " .. blur .. " | " .. bars, 1, "")
        end)
    end
    return false
end

local function assemble()
    local manifest_path = discover_manifest()
    if manifest_path == nil then
        log("Could not find resolve_manifest.json. Place it next to AnimeEditorPlus.xml or set AEP_RESOLVE_MANIFEST.")
        return
    end
    log("Manifest: " .. manifest_path)
    local raw = read_file(manifest_path)
    if raw == nil then
        log("Failed to read manifest")
        return
    end
    local ok, manifest = pcall(parse_json, raw)
    if not ok or type(manifest) ~= "table" then
        log("JSON parse failed: " .. tostring(manifest))
        return
    end
    if manifest.timeline == nil then
        manifest.timeline = {
            otio = join_path(dirname(manifest_path), "AnimeEditorPlus.otio"),
            xml = join_path(dirname(manifest_path), "AnimeEditorPlus.xml"),
        }
    end

    local resolve_app = get_resolve()
    if resolve_app == nil then
        log("Resolve() is unavailable in this host")
        return
    end
    local project_manager = safe_call("GetProjectManager", function()
        return resolve_app:GetProjectManager()
    end)
    if project_manager == nil then
        log("No project manager")
        return
    end
    local project = safe_call("GetCurrentProject", function()
        return project_manager:GetCurrentProject()
    end)
    if project == nil then
        log("Open or create a Resolve project first")
        return
    end
    local mediaPool = safe_call("GetMediaPool", function()
        return project:GetMediaPool()
    end)
    configure_color_rec709(project)
    import_media(mediaPool, manifest)
    local timeline = import_timeline(mediaPool, manifest)
    if timeline == nil then
        timeline = safe_call("GetCurrentTimeline", function()
            return project:GetCurrentTimeline()
        end)
    end
    if timeline == nil then
        log("Timeline import failed; media/stems may still be in the Media Pool")
    else
        safe_call("SetCurrentTimeline", function()
            return project:SetCurrentTimeline(timeline)
        end)
    end
    local marker_count = add_markers(timeline, manifest)
    log("Markers added: " .. tostring(marker_count))
    apply_shared_lut(project, timeline, manifest)
    apply_clip_fusion_macros(timeline, manifest)
    apply_fusion_titles(timeline, manifest)
    stage_presets(timeline, manifest)
    log("AEP assemble complete (Resolve Free 18.6)")
end

assemble()
