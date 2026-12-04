"""Selectable orthographic projections of real observed points, with exact provenance."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _draw_metric_legend(image, mapping, right, down, forward, scale):
    """Screen directions are computed from the projection, derived from calibrated geometry."""
    size=image.width
    if size<512:
        return {'world_positive_axes_screen_xy':{name:[float(axis@right),float(axis@down)]
            for name,axis in zip('XYZ',np.eye(3))},'pixels_per_metre':float(scale),
            'legend_pixel_bounds':None,'annotation_pixels_selectable':False}
    width,height=220,155
    panels=[(10,50),(size-width-10,50),(10,size-height-30),(size-width-10,size-height-30)]
    x,y=min(panels,key=lambda p:np.count_nonzero(mapping[p[1]:p[1]+height,p[0]:p[0]+width]>=0))
    mapping[y:y+height,x:x+width]=-1
    draw=ImageDraw.Draw(image)
    draw.rectangle((x,y,x+width-1,y+height-1),fill=(245,245,245),outline=(160,160,160))
    draw.text((x+8,y+5),'WORLD directions / metres',fill='black')
    origin=np.array([x+102,y+72],float)
    directions={}
    for axis,color,name in zip(np.eye(3),[(195,35,35),(20,125,45),(35,65,205)],['X','Y','Z']):
        projected=np.array([axis@right,axis@down])
        directions[name]=projected.tolist()
        end=origin+43*projected
        if np.linalg.norm(projected)<.05:
            draw.text((x+8,y+99),f'+{name}: '+('toward viewer' if axis@forward<0 else 'away from viewer'),fill=color)
            continue
        draw.line([tuple(origin),tuple(end)],fill=color,width=3)
        unit=projected/np.linalg.norm(projected);perp=np.array([-unit[1],unit[0]])
        draw.polygon([tuple(end),tuple(end-8*unit+4*perp),tuple(end-8*unit-4*perp)],fill=color)
        label=end+7*unit
        draw.text(tuple(label),f'+{name}',fill=color,anchor='mm')
    # A 1/2/5 metric scale in the image plane; length is exact for this
    # orthographic projection, independent of scene depth.
    ideal=130/scale
    power=10.**np.floor(np.log10(ideal))
    length=max(v*power for v in (1,2,5) if v*power<=ideal)
    start=(x+12,y+126);end=(start[0]+length*scale,start[1])
    draw.line([start,end],fill='black',width=3)
    for px in (start[0],end[0]):draw.line([(px,start[1]-4),(px,start[1]+4)],fill='black',width=2)
    draw.text((x+12,y+137),f'{length:g} m (image-plane scale)',fill='black')
    return {'world_positive_axes_screen_xy':directions,'pixels_per_metre':float(scale),
        'scale_bar_m':float(length),'legend_pixel_bounds':[x,y,x+width,y+height],
        'annotation_pixels_selectable':False}


def _point_index_map(x, y, depth, size, radius):
    from scipy.ndimage import minimum_filter

    valid = ((x >= -radius) & (x < size + radius)
        & (y >= 45 - radius) & (y < size - 25 + radius) & ~np.isnan(depth))
    source = np.flatnonzero(valid).astype(np.int32)
    # Ranking by (depth, point index) makes both the nearest-centre
    # reduction and the square footprint minimum preserve the same winner.
    ranked_source = source[np.lexsort((source, depth[source]))]
    padded_size = size + 2 * radius
    pixels = (y[ranked_source] + radius) * padded_size + x[ranked_source] + radius
    empty = len(source)
    centre = np.full(padded_size * padded_size, empty, dtype=np.int32)
    np.minimum.at(centre, pixels, np.arange(empty, dtype=np.int32))
    footprint = minimum_filter(centre.reshape(padded_size, padded_size),
        size=2 * radius + 1, mode='constant', cval=empty)
    winners = footprint[radius:radius + size, radius:radius + size]
    mapped = winners < empty
    index_map = np.full((size, size), -1, dtype=np.int32)
    index_map[mapped] = ranked_source[winners[mapped]]
    index_map[:45] = -1
    index_map[size - 25:] = -1
    return index_map


def rasterize(points, rgb, mode='height', eye=(0, 0, 1), size=1024, viewport_points=None,
              footprint_pixels=3):
    """Orthographic z-buffer: each painted pixel indexes one actual input point."""
    if type(footprint_pixels) is not int or footprint_pixels < 1 or footprint_pixels % 2 != 1:
        raise ValueError('Point footprint must be a positive odd integer')
    radius = footprint_pixels // 2
    points = np.asarray(points)
    if len(points) < 30 or not np.isfinite(points).all():
        raise ValueError('Insufficient finite observed points')
    forward = -np.asarray(eye, float)
    if not np.isfinite(forward).all() or np.linalg.norm(forward)<1e-8:
        raise ValueError('Virtual viewing direction must be finite and nonzero')
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    if np.linalg.norm(right) < 1e-6: right = np.array([1.,0.,0.])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    horizontal, vertical, depth = points @ right, points @ down, points @ forward
    viewport = points if viewport_points is None else np.asarray(viewport_points)
    viewport_x,viewport_y=viewport@right,viewport@down
    x0,x1,y0,y1 = viewport_x.min(),viewport_x.max(),viewport_y.min(),viewport_y.max()
    scale = (size-120) / max(x1-x0,y1-y0,1e-6)
    x = np.rint((horizontal-(x0+x1)/2)*scale+size/2).astype(int)
    y = np.rint((vertical-(y0+y1)/2)*scale+size/2+20).astype(int)
    index_map = _point_index_map(x, y, depth, size, radius)
    picture=np.full((size,size,3),225,np.uint8)
    mapped=index_map>=0
    if mode=='rgb':
        picture[mapped]=rgb[index_map[mapped]]
    elif mode=='height':
        from matplotlib import colormaps
        low,high=points[:,2].min(),points[:,2].max()
        value=(points[:,2]-low)/max(high-low,1e-6)
        colors=np.round(colormaps['viridis'](value)[:,:3]*255).astype(np.uint8)
        picture[mapped]=colors[index_map[mapped]]
    else: raise ValueError('Unknown render mode')
    image=Image.fromarray(picture)
    draw=ImageDraw.Draw(image)
    label='OBSERVED point cloud / '+mode+' / '+('top view' if np.array_equal(eye,(0,0,1)) else 'oblique view')
    draw.text((18,12),label,fill='black')
    legend='RGB from observed surfaces.' if mode=='rgb' else 'Height: purple low, yellow high.'
    draw.text((18,size-20),'Grey = unknown. '+legend+' Each surface pixel maps to an observed point.',fill='black')
    metric=_draw_metric_legend(image,index_map,right,down,forward,scale)
    return image,index_map,{'mode':mode,'virtual_camera_eye_direction':list(eye),
        'projection':'orthographic','point_footprint_pixels':footprint_pixels,'painted_pixel_count':int(mapped.sum()),
        'point_footprint_half_width_m':float(radius/scale),
        'viewport':'all input points' if viewport_points is None else 'explicit reference points; display crop only',
        'hidden_surface_completion':False,'per_pixel_point_index_saved':True,**metric}


def annotate_groups(image, mapping, group_ids):
    """Label visible geometric groups and make every label pixel unselectable."""
    group_ids=np.asarray(group_ids)
    if group_ids.ndim!=1 or np.any(group_ids<0) or not np.issubdtype(group_ids.dtype,np.integer):
        raise ValueError('group_ids must be a one-dimensional nonnegative integer array')
    if np.any(mapping>=len(group_ids)):
        raise ValueError('group_ids must align with the point table')
    visible=mapping>=0
    visible_groups=np.zeros(mapping.shape,np.int64)
    visible_groups[visible]=group_ids[mapping[visible]]
    draw=ImageDraw.Draw(image)
    labels=[]
    for group_id in sorted(int(v) for v in np.unique(visible_groups) if v>0):
        pixels=np.argwhere(visible_groups==group_id)
        # Keep the centre surface available for pointing. Place the small tag
        # near the visible group's upper-left display extent instead.
        corner=np.min(pixels,axis=0)
        py,px=pixels[np.argmin(np.sum((pixels-corner)**2,axis=1))]
        label=f'G{group_id}'
        text_box=draw.textbbox((0,0),label)
        width=text_box[2]-text_box[0]+8
        height=text_box[3]-text_box[1]+8
        x0=int(np.clip(px-width//2,0,image.width-width))
        y0=int(np.clip(py-height//2,0,image.height-height))
        x1,y1=x0+width,y0+height
        draw.rectangle((x0,y0,x1-1,y1-1),fill=(255,255,255),outline=(0,0,0))
        draw.text((x0+4-text_box[0],y0+4-text_box[1]),label,fill=(0,0,0))
        mapping[y0:y1,x0:x1]=-1
        labels.append({'group_id':group_id,'bounds_xyxy':[x0,y0,x1,y1]})
    return labels


def annotate_reference_points(image, mapping, points, group_ids, *, grid, preferred_ids=None):
    """Pick distinct visible point IDs from a grid over the observed silhouette."""
    height, width = mapping.shape
    stride = max(1, width // 256)
    coarse = mapping[45:height-25:stride, ::stride]
    y, x = np.nonzero((coarse >= 0) & (group_ids[coarse] > 0))
    if not len(x):
        return []
    x, y = x * stride, 45 + y * stride
    pixel = np.column_stack((x, y))
    ids = mapping[y, x]
    low = pixel.min(axis=0)
    span = pixel.max(axis=0) - low + 1
    cells = (pixel - low) * grid // span
    cell_index = cells[:, 1] * grid + cells[:, 0]
    offsets = (pixel - low) * grid / span - cells - .5
    score = np.square(offsets).sum(axis=1)
    if preferred_ids is not None:
        score += ~preferred_ids[ids]

    # Place dots before rendering text so adjacent cells cannot choose the
    # same raster splat, or place a large cluster of overlapping numbers.
    chosen = []
    for cell in np.unique(cell_index):
        candidates = np.flatnonzero(cell_index == cell)
        if chosen:
            gap = np.abs(pixel[candidates, None] - pixel[chosen]).max(axis=-1)
            apart = (gap >= 20).all(axis=1) & ~np.isin(ids[candidates], ids[chosen])
            candidates = candidates[apart]
        if len(candidates):
            chosen.append(candidates[np.argmin(score[candidates])])

    from PIL import ImageFont
    font = ImageFont.load_default(size=9)
    mask = Image.new('1', image.size)
    dark = ImageDraw.Draw(mask)
    draw = ImageDraw.Draw(image)
    labels = []
    for index in chosen:
        px, py = (int(value) for value in pixel[index])
        label = str(len(labels)+1)
        ring = (px-2, py-2, px+2, py+2)
        left = px+4 if px+17 < width else px-17
        position = (left, max(51, min(py, height-31)))
        dark.ellipse(ring, outline=1)
        dark.text(position, label, anchor='lm', font=font, fill=1, stroke_width=1)
        draw.ellipse(ring, outline=(255, 93, 183))
        draw.text(position, label, anchor='lm', font=font, fill='white', stroke_width=1,
                  stroke_fill=(63, 18, 45))
        point_id = ids[index]
        labels.append({'label': label, 'pixel_xy': [px, py], 'group_id': int(group_ids[point_id]),
                       'observed_world_xyz_m': points[point_id].tolist()})
    for index in chosen:
        px, py = (int(value) for value in pixel[index])
        dark.point((px, py), fill=0)
    mapping[np.asarray(mask)] = -1
    return labels


def write_views(cloud_file, sources, folder, prefix, eye, *, role, selectable=True,
                group_ids=None, directions=None, footprint_pixels=9, viewport_points=None,
                viewports=None, size=1024, point_grid=None):
    """Selected projections share an unchanged point table and exact local maps."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    cloud_file=Path(cloud_file).resolve()
    with np.load(cloud_file) as data:
        points=data['world_xyz_m'];rgb=data['rgb']
    if group_ids is not None:
        group_ids=np.asarray(group_ids)
        if group_ids.shape!=(len(points),):
            raise ValueError('group_ids must align with the point table')
        group_file=(folder/(prefix+'_groups.npz')).resolve()
        np.savez_compressed(group_file,point_group_ids=group_ids)
    if len(points)<30:return []
    eye=np.asarray(eye,float)
    if np.linalg.norm(eye)<1e-8:raise ValueError('Missing source view direction')
    angle=np.radians(35)
    turn=np.array([[np.cos(angle),-np.sin(angle),0],
                   [np.sin(angle),np.cos(angle),0],[0,0,1]])
    directions=[('face',eye),('oblique',turn@eye),('top',(0,0,1))] if directions is None else directions
    views=[]
    for name,direction in directions:
        view_id=prefix+'_'+name
        viewport = viewport_points if viewports is None else viewports.get(name, viewport_points)
        picture,mapping,meta=rasterize(points,rgb,'rgb',tuple(direction),size=size,
            footprint_pixels=min(footprint_pixels, 2*(size//256)+1),
            viewport_points=viewport)
        if group_ids is not None:
            meta['component_label_bounds_xyxy']=annotate_groups(picture,mapping,group_ids)
            meta['point_group_ids_file']=str(group_file)
            meta['group_ids']=[int(value) for value in np.unique(group_ids)]
            if selectable and point_grid and name == point_grid[0]:
                meta['reference_points'] = annotate_reference_points(
                    picture, mapping, points, group_ids, grid=point_grid[1])
        # Labels occupy only the unmapped header, never an indexed cloud pixel.
        ImageDraw.Draw(picture).text((18,30),view_id+' / '+role,fill='black')
        image_file=(folder/(view_id+'.png')).resolve();picture.save(image_file)
        map_file=(folder/(view_id+'.npz')).resolve()
        np.savez_compressed(map_file,point_index=mapping)
        view={'view_id':view_id,'image_file':str(image_file),
            'index_map_file':str(map_file),'cloud_file':str(cloud_file),
            'sources':sources,'role':role,'selectable':bool(selectable),
            'width':size,'height':size,'point_count':len(points),**meta}
        views.append(view)
    (folder/(prefix+'_views.json')).write_text(json.dumps(views,indent=2))
    return views


def _annotate_wrist_axes(image, mapping, frame):
    from .image_axes import annotate_world_axes

    compass, metadata = annotate_world_axes(
        np.asarray(image), frame['world_from_camera'], compact=True)
    left, top, right, bottom = metadata['panel_bounds_xyxy']
    width, height = right - left, bottom - top
    positions = [(x, y) for y in (49, image.height - 30 - height)
                 for x in (8, image.width - 8 - width)]
    x, y = min(positions, key=lambda corner: np.count_nonzero(
        mapping[corner[1]:corner[1] + height, corner[0]:corner[0] + width] >= 0))
    image.paste(Image.fromarray(compass[top:bottom, left:right]), (x, y))
    mapping[y:y + height, x:x + width] = -1


def _annotate_wrist_entry(image, mapping, frame, opening, crop_centre, scale):
    # Project the capture-time direction through the same perspective and crop
    # as the source points. Paint through a mask so ink never selects a point.
    origin = np.asarray(opening['origin_world_m'])
    direction = np.asarray(opening['inward_world'])
    transform = np.asarray(frame['world_from_camera'])
    world = np.stack((origin, origin + .055 * direction))
    camera = (world - transform[:3, 3]) @ transform[:3, :3]
    if (camera[:, 2] <= 0).any():
        return
    projected = camera @ np.asarray(frame['K']).T
    start, end = ((projected[:, :2] / projected[:, 2:] - crop_centre) * scale
                  + [image.width / 2, image.height / 2 + 12])
    if not (12 <= start[0] < image.width - 12 and 54 <= start[1] < image.height - 45):
        return
    delta = end - start
    length = np.linalg.norm(delta)
    mask = Image.new('L', image.size)
    draw = ImageDraw.Draw(mask)
    x, y = start
    if length < 6:
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline=255, width=2)
        if direction @ transform[:3, 2] > 0:
            draw.line((x - 3, y - 3, x + 3, y + 3), fill=255, width=2)
            draw.line((x - 3, y + 3, x + 3, y - 3), fill=255, width=2)
        else:
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=255)
    else:
        axis = delta / length
        sideways = np.array([-axis[1], axis[0]])
        end = start + axis * min(length, image.width * .12)
        base = end - axis * min(9, length * .6)
        draw.line([tuple(start), tuple(end)], fill=255, width=3)
        draw.polygon([tuple(end), tuple(base + 4 * sideways),
                      tuple(base - 4 * sideways)], fill=255)
    label_x = np.clip(x + 9, 8, image.width - 87)
    draw.text((label_x, max(46, y - 23)), 'INTO OPENING', fill=255)
    image.paste((255, 226, 65), mask=mask)
    mapping[np.asarray(mask) != 0] = -1


def write_wrist_view(source_view, frame, observation_id, folder, *, mark_points=False,
                     placement_patch=None, opening_direction=None):
    """Crop and reframe original samples in the recorded wrist perspective."""
    matches = [i for i, source in enumerate(source_view['sources'])
        if source['observation_id'] == observation_id and source['camera'] == frame['camera']
        and source['source_step'] == frame['step']]
    if not matches:
        return None
    with np.load(source_view['cloud_file']) as cloud:
        indices = np.flatnonzero(np.isin(cloud['source_index'], matches))
        pixels = cloud['pixel_xy'][indices].astype(int)
        colours = cloud['rgb'][indices]
        points = cloud['world_xyz_m'] if mark_points else None
    if len(pixels) < 32:
        return None

    viewport = pixels
    groups = None
    if source_view.get('point_group_ids_file'):
        with np.load(source_view['point_group_ids_file']) as data:
            groups = data['point_group_ids']
        foreground = groups[indices] > 0
        if foreground.sum() >= 32:
            viewport = pixels[foreground]
    span = np.ptp(viewport, axis=0)
    margin = max(12., .03 * span.max())
    low, high = viewport.min(axis=0) - margin, viewport.max(axis=0) + margin
    in_crop = ((pixels >= low) & (pixels <= high)).all(axis=1)
    indices, pixels, colours = indices[in_crop], pixels[in_crop], colours[in_crop]
    depth = frame['depth_m'][pixels[:, 1], pixels[:, 0]]
    size = source_view.get('width', 1024)
    if size not in (256, 512, 1024):
        size = 1024
    scale = (size - (100 if size == 256 else 140)) / max(high - low)
    crop_centre = (low + high) / 2
    x, y = np.rint((pixels - crop_centre) * scale + [size / 2, size / 2 + 12]).astype(int).T
    radius = int(np.clip(np.ceil(scale), 1, 2) if size == 256 else np.clip(np.ceil(scale), 2, 4))
    mapping = _point_index_map(x, y, depth, size, radius)
    mapped = mapping >= 0
    picture = np.full((size, size, 3), 225, np.uint8)
    picture[mapped] = colours[mapping[mapped]]
    mapping[mapped] = indices[mapping[mapped]]

    view_id = source_view['view_id'] + '_interior_wrist'
    image = Image.fromarray(picture)
    if opening_direction:
        _annotate_wrist_entry(image, mapping, frame, opening_direction, crop_centre, scale)
    _annotate_wrist_axes(image, mapping, frame)
    labels = annotate_groups(image, mapping, groups) if groups is not None else []
    reference_points = []
    if points is not None and groups is not None and source_view['selectable']:
        preferred = None
        if placement_patch is not None:
            x0, y0, x1, y1 = placement_patch['bounds_xyxy']
            preferred = np.zeros(len(points), dtype=bool)
            preferred[indices] = ((pixels[:, 0] >= x0) & (pixels[:, 0] < x1)
                & (pixels[:, 1] >= y0) & (pixels[:, 1] < y1)
                & (np.abs(points[indices, 2] - placement_patch['world_height_m']) <= .006))
        reference_points = annotate_reference_points(image, mapping, points, groups,
                                                     grid=5, preferred_ids=preferred)
    draw = ImageDraw.Draw(image)
    draw.text((18, 12), 'OBSERVED point cloud / supplemental wrist perspective', fill='black')
    draw.text((18, 30), f'{view_id} / {observation_id}', fill='black')
    draw.text((18, size - 20), 'Grey = unknown. Observed points only. Confirm the opening and support in this view.', fill='black')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    image_file = (folder / (view_id + '.png')).resolve()
    map_file = image_file.with_suffix('.npz')
    image.save(image_file)
    np.savez_compressed(map_file, point_index=mapping)
    view = {key: source_view[key] for key in ('cloud_file', 'sources', 'selectable',
        'point_count', 'point_group_ids_file', 'group_ids') if key in source_view}
    return {**view, 'view_id': view_id, 'image_file': str(image_file),
        'index_map_file': str(map_file), 'role': 'supplemental wrist surfaces',
        'projection_role': 'interior_wrist', 'projection': 'recorded_wrist_perspective',
        'world_from_camera': np.asarray(frame['world_from_camera']).tolist(),
        'source_step': frame['step'], 'observation_id': observation_id,
        'width': size, 'height': size, 'mode': 'rgb',
        'point_footprint_pixels': 2 * radius + 1, 'component_label_bounds_xyxy': labels,
        'reference_points': reference_points,
        'opening_direction': opening_direction}


def public_view(view):
    keys=['view_id','role','selectable','width','height','point_count','mode']
    keys.extend(key for key in ('point_footprint_pixels','point_footprint_half_width_m','pixels_per_metre')
        if key in view)
    if 'component_label_bounds_xyxy' in view:keys.append('component_label_bounds_xyxy')
    if 'group_ids' in view:keys.append('group_ids')
    for key in ('height_range_world_z_m','same_pixel_map_as','coordinate_estimate',
            'view_kind','snapshot_id','source_step','selection_scope','carry_reference_eligible',
            'slot_target_hint','display_bounds_world_m','coverage','framing_changed',
            'measurement_kind','historical_points_fused','projection_role','observation_id'):
        if key in view:keys.append(key)
    result={key:view[key] for key in keys}
    if view.get('opening_direction'):
        result['opening_direction'] = view['opening_direction']
    if view.get('reference_points'):
        result['reference_points'] = view['reference_points']
        result['reference_point_scope'] = ('Numbers index measured surface samples in this bitmap. '
            'Coordinates are at capture. Verify the support in the image and check owner motion.')
    result['source_observations']=[{key:source[key] for key in ('observation_id','source_step','camera') if key in source}
        for source in view.get('sources',[])]
    result['group_scope']='Frozen point table of this view only; G numbers are not persistent object identities across repackaging or source steps.'
    return result


def height_auxiliary(view, folder):
    """Recolour the exact indexed RGB view; no reprojection or new geometry."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    with np.load(view['cloud_file']) as data:
        heights=data['world_xyz_m'][:,2].copy()
    with np.load(view['index_map_file']) as data:mapping=data['point_index'].copy()
    low,high=float(heights.min()),float(heights.max())
    from matplotlib import colormaps
    colors=np.round(colormaps['viridis']((heights-low)/max(high-low,1e-6))[:,:3]*255).astype(np.uint8)
    picture=np.asarray(Image.open(view['image_file']).convert('RGB')).copy()
    mapped=mapping>=0
    picture[mapped]=colors[mapping[mapped]]
    picture=Image.fromarray(picture)
    draw=ImageDraw.Draw(picture)
    # Only the already unselectable header/footer are rewritten. Group labels,
    # compass, viewport and all surface-to-point indices remain exactly aligned.
    draw.rectangle((0,0,picture.width-1,44),fill=(225,225,225))
    title = ('REGISTERED POSE ESTIMATE / world height / earlier observed samples' if view.get('coordinate_estimate')
        else 'OBSERVED point cloud / world height / same indexed RGB projection')
    draw.text((18,12),title,fill='black')
    identity=view['view_id']+'_height'
    draw.text((18,30),identity+f' / World Z: purple {low:.3f} m to yellow {high:.3f} m',fill='black')
    draw.rectangle((0,picture.height-25,picture.width-1,picture.height-1),fill=(225,225,225))
    footer = ('Grey = unknown. Z is estimated after registration; original capture times remain historical.' if view.get('coordinate_estimate')
        else 'Grey = unknown. Height is observed world Z, not semantic surface identity.')
    draw.text((18,picture.height-20),footer,fill='black')
    image_file=(folder/(identity+'.png')).resolve()
    picture.save(image_file)
    result={**view,'mode':'height','height_range_world_z_m':[low,high],
        'same_pixel_map_as':view['view_id'],'view_id':identity,
        'image_file':str(image_file)}
    (folder/(identity+'.json')).write_text(json.dumps(result,indent=2))
    return result


def resolve_cloud_point(anchor, allowed_views, local_views):
    """Exact displayed pixel -> unchanged point ID -> XYZ. No nearest snapping."""
    identity=anchor.get('view_id')
    allowed={v['view_id']:v for v in allowed_views}
    local={v['view_id']:v for v in local_views}
    if identity not in allowed or identity not in local:
        raise ValueError('Cloud view was not supplied to the agent')
    view=local[identity]
    if not allowed[identity]['selectable'] or not view['selectable']:
        raise ValueError('Historical shape is stale; select a current cloud point')
    pixel=anchor.get('pixel_xy')
    if not isinstance(pixel,list) or len(pixel)!=2 or any(type(v) is not int for v in pixel):
        raise ValueError('cloud_point requires integer pixel_xy')
    x,y=pixel
    with np.load(view['index_map_file']) as data:mapping=data['point_index']
    if not (0<=x<mapping.shape[1] and 0<=y<mapping.shape[0]):
        raise ValueError('Cloud pixel outside supplied image')
    index=int(mapping[y,x])
    if index<0:raise ValueError('Cloud pixel is unknown/background; no observed point (no snapping)')
    with np.load(view['cloud_file']) as data:
        if index>=len(data['world_xyz_m']):raise ValueError('Invalid cloud point index')
        point=data['world_xyz_m'][index].astype(float)
        provenance={'cloud_view_id':identity,'cloud_pixel_xy':pixel,'cloud_point_index':index,
            'cloud_file':view['cloud_file'],'cloud_role':view['role']}
        if view.get('view_kind') == 'current_measurement_context':
            provenance.update(binding_scope='single_sample_context',
                carry_reference_eligible=False, snapshot_id=view['snapshot_id'],
                measurement_kind=view['measurement_kind'])
        if view.get('coordinate_estimate'):
            provenance['coordinate_estimate'] = view['coordinate_estimate']
        if 'source_index' in data and 'pixel_xy' in data:
            source=int(data['source_index'][index])
            if source>=len(view['sources']):raise ValueError('Invalid cloud source index')
            provenance.update(source_observation=view['sources'][source],
                source_pixel_xy=data['pixel_xy'][index].tolist())
        if view.get('point_group_ids_file'):
            with np.load(view['point_group_ids_file']) as groups:
                ids=groups['point_group_ids']
            if ids.shape!=(len(data['world_xyz_m']),):
                raise ValueError('Observed group IDs do not align with the point table')
            actual=int(ids[index])
            requested=anchor.get('group_id')
            if type(requested) is not int or requested!=actual:
                raise ValueError('Cloud point group mismatch: requested group_id='+str(requested)+
                    ', actual group_id='+str(actual)+', observed world_xyz_m='+json.dumps(point.tolist())+
                    '. G0 is unlabelled/excluded geometry, not a semantic object. '
                    'Select a visible point in the intended group; no snapping or motion was performed.')
            provenance['cloud_group_id']=actual
    if not np.isfinite(point).all():raise ValueError('Nonfinite observed cloud point')
    return point,provenance
