def norm_angle(a):
    return math.atan2(math.sin(a), math.cos(a))

def make_l_model(nx_s, ny_s, nx_h, ny_h):
    xs = np.linspace(0.004, 0.146, nx_s)
    ys = np.linspace(-0.021, 0.021, ny_s)
    gx, gy = np.meshgrid(xs, ys)
    shaft = np.column_stack((gx.ravel(), gy.ravel()))
    xh = np.linspace(0.154, 0.196, nx_h)
    yh = np.linspace(-0.021, 0.096, ny_h)
    hx, hy = np.meshgrid(xh, yh)
    head = np.column_stack((hx.ravel(), hy.ravel()))
    return np.vstack((shaft, head))

def voxel_downsample_2d(xy, cell):
    if len(xy) == 0:
        return xy
    min_x = float(np.min(xy[:, 0]))
    min_y = float(np.min(xy[:, 1]))
    ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
    iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
    stride = int(np.max(iy)) + 10
    keys = ix * stride + iy
    uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    sx = np.bincount(inv, weights=xy[:, 0]) / cnt
    sy = np.bincount(inv, weights=xy[:, 1]) / cnt
    return np.column_stack((sx, sy))

def dist_to_l_sq(px, py):
    d1x = np.maximum(np.maximum(0.0 - px, px - 0.2), 0.0)
    d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
    d1sq = d1x * d1x + d1y * d1y
    d2x = np.maximum(np.maximum(0.15 - px, px - 0.2), 0.0)
    d2y = np.maximum(np.maximum(0.0 - py, py - 0.1), 0.0)
    d2sq = d2x * d2x + d2y * d2y
    return np.minimum(d1sq, d2sq)

def score_l_pose(tx, ty, yaw, xy_ds, model_xy):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    cap = 0.04 * 0.04
    d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap)
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap)
    return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))

def fit_tool_pose(pts):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 10:
        return None
    med_xy = np.median(pts[:, :2], axis=0)
    r_xy = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
    pts = pts[r_xy < 0.35]
    if len(pts) < 10:
        return None
    med_z = float(np.median(pts[:, 2]))
    pts = pts[np.abs(pts[:, 2] - med_z) < 0.05]
    if len(pts) < 10:
        return None
    z_top = float(np.percentile(pts[:, 2], 95))
    top_pts = pts[pts[:, 2] >= z_top - 0.015]
    if len(top_pts) >= 20:
        use_pts = top_pts
    else:
        use_pts = pts
    tool_z = float(np.median(use_pts[:, 2]) - 0.025)
    xy = use_pts[:, :2]
    xy_coarse = voxel_downsample_2d(xy, 0.008)
    xy_fine = voxel_downsample_2d(xy, 0.005)
    model_coarse = make_l_model(15, 5, 5, 12)
    model_fine = make_l_model(21, 7, 7, 18)
    best_score = 1000000000.0
    best_tx = float(np.mean(xy[:, 0])) - 0.12045
    best_ty = float(np.mean(xy[:, 1])) - 0.01705
    best_yaw = 0.0
    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))
    for yaw in np.linspace(-1.31, 1.31, 51):
        yw = float(yaw)
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo = float(np.percentile(rx, 1))
        x_hi = float(np.percentile(rx, 99))
        y_lo = float(np.percentile(ry, 1))
        y_hi = float(np.percentile(ry, 99))
        loc_candidates = [(0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375), (c * cx_mean + s * cy_mean - 0.12045, -s * cx_mean + c * cy_mean - 0.01705)]
        for lx0, ly0 in loc_candidates:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            sc = score_l_pose(tx, ty, yw, xy_coarse, model_coarse)
            if sc < best_score:
                best_score = sc
                best_tx = tx
                best_ty = ty
                best_yaw = yw
    step_xy = 0.008
    step_yaw = 0.05
    best_score = score_l_pose(best_tx, best_ty, best_yaw, xy_fine, model_fine)
    for round_idx in range(9):
        improved = True
        tries = 0
        while improved and tries < 4:
            improved = False
            tries += 1
            cur_tx = best_tx
            cur_ty = best_ty
            cur_yaw = best_yaw
            for dx in (-step_xy, 0.0, step_xy):
                for dy in (-step_xy, 0.0, step_xy):
                    for dyaw in (-step_yaw, 0.0, step_yaw):
                        if dx == 0.0 and dy == 0.0 and (dyaw == 0.0):
                            continue
                        sc = score_l_pose(cur_tx + dx, cur_ty + dy, cur_yaw + dyaw, xy_fine, model_fine)
                        if sc < best_score:
                            best_score = sc
                            best_tx = cur_tx + dx
                            best_ty = cur_ty + dy
                            best_yaw = cur_yaw + dyaw
                            improved = True
        step_xy *= 0.5
        step_yaw *= 0.5
    return (np.array([best_tx, best_ty, tool_z], dtype=float), norm_angle(best_yaw))

def perceive(robot, ctx):

    def wrap_angle(a):
        return math.atan2(math.sin(a), math.cos(a))

    def keep_main_cluster(pts, cell=0.03):
        med = np.median(pts, axis=0)
        dist = np.linalg.norm(pts - med, axis=1)
        pts = pts[dist < 0.45]
        if len(pts) < 10:
            return pts
        mn = np.min(pts, axis=0)
        ijk = np.floor((pts - mn) / cell).astype(np.int64)
        uniq, inv = np.unique(ijk, axis=0, return_inverse=True)
        if len(uniq) == 0:
            return pts
        if len(uniq) > 800:
            med_xy = np.median(pts[:, :2], axis=0)
            r = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
            return pts[r < 0.25]
        vox_map = {}
        for idx in range(len(uniq)):
            vox_map[int(uniq[idx, 0]), int(uniq[idx, 1]), int(uniq[idx, 2])] = idx
        counts = np.bincount(inv, minlength=len(uniq))
        visited = [False] * len(uniq)
        best_size = -1
        best_comp = []
        for start in range(len(uniq)):
            if visited[start]:
                continue
            stack = [start]
            visited[start] = True
            comp = []
            size = 0
            while stack:
                cur = stack.pop()
                comp.append(cur)
                size += int(counts[cur])
                vx = int(uniq[cur, 0])
                vy = int(uniq[cur, 1])
                vz = int(uniq[cur, 2])
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            if dx == 0 and dy == 0 and (dz == 0):
                                continue
                            nb = vox_map.get((vx + dx, vy + dy, vz + dz))
                            if nb is not None and (not visited[nb]):
                                visited[nb] = True
                                stack.append(nb)
            if size > best_size:
                best_size = size
                best_comp = comp
        keep_vox = np.zeros(len(uniq), dtype=bool)
        for v in best_comp:
            keep_vox[v] = True
        return pts[keep_vox[inv]]

    def extract_top_slice(pts):
        z_vals = pts[:, 2]
        z_hi = float(np.percentile(z_vals, 96))
        z_lo_cut = z_hi - 0.016
        cand = pts[z_vals >= z_lo_cut]
        if len(cand) < 15:
            cand = pts
        cz = cand[:, 2]
        z_min = float(np.min(cz))
        z_max = float(np.max(cz))
        if z_max - z_min > 0.002 and len(cz) >= 20:
            n_bins = max(4, int(math.ceil((z_max - z_min) / 0.002)))
            hist, edges = np.histogram(cz, bins=n_bins, range=(z_min, z_max))
            peak_idx = int(np.argmax(hist))
            peak_z = 0.5 * float(edges[peak_idx] + edges[peak_idx + 1])
            near = cz[np.abs(cz - peak_z) <= 0.008]
            z_top = float(np.median(near)) if len(near) >= 5 else peak_z
        else:
            z_top = float(np.median(cz))
        top_pts = pts[np.abs(pts[:, 2] - z_top) <= 0.014]
        if len(top_pts) < 20:
            top_pts = cand
        return (top_pts, z_top - 0.025)

    def voxel_ds_2d(xy, cell, max_pts):
        if len(xy) == 0:
            return xy
        min_x = float(np.min(xy[:, 0]))
        min_y = float(np.min(xy[:, 1]))
        ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
        iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
        stride = int(np.max(iy)) + 10
        keys = ix * stride + iy
        uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
        sx = np.bincount(inv, weights=xy[:, 0]) / cnt
        sy = np.bincount(inv, weights=xy[:, 1]) / cnt
        out = np.column_stack((sx, sy))
        if len(out) > max_pts:
            sel = np.linspace(0, len(out) - 1, max_pts).astype(np.int64)
            out = out[sel]
        return out

    def build_model(nx_s, ny_s, nx_h, ny_h):
        xs = np.linspace(0.004, 0.146, nx_s)
        ys = np.linspace(-0.021, 0.021, ny_s)
        gx, gy = np.meshgrid(xs, ys)
        shaft = np.column_stack((gx.ravel(), gy.ravel()))
        xh = np.linspace(0.154, 0.196, nx_h)
        yh = np.linspace(-0.021, 0.096, ny_h)
        hx, hy = np.meshgrid(xh, yh)
        head = np.column_stack((hx.ravel(), hy.ravel()))
        return np.vstack((shaft, head))
    cx_loc = 0.12045454545454545
    cy_loc = 0.017045454545454544

    def centroid_to_origin(cx, cy, yaw):
        c = math.cos(yaw)
        s = math.sin(yaw)
        return (cx - (c * cx_loc - s * cy_loc), cy - (s * cx_loc + c * cy_loc))

    def origin_to_centroid(tx, ty, yaw):
        c = math.cos(yaw)
        s = math.sin(yaw)
        return (tx + (c * cx_loc - s * cy_loc), ty + (s * cx_loc + c * cy_loc))

    def score_pose(cx, cy, yaw, xy_ds, model_xy):
        c = math.cos(yaw)
        s = math.sin(yaw)
        dx = xy_ds[:, 0] - cx
        dy = xy_ds[:, 1] - cy
        lx = c * dx + s * dy + cx_loc
        ly = -s * dx + c * dy + cy_loc
        d1x = np.maximum(np.maximum(0.0 - lx, lx - 0.2), 0.0)
        d1y = np.maximum(np.maximum(-0.025 - ly, ly - 0.025), 0.0)
        d1sq = d1x * d1x + d1y * d1y
        d2x = np.maximum(np.maximum(0.15 - lx, lx - 0.2), 0.0)
        d2y = np.maximum(np.maximum(0.0 - ly, ly - 0.1), 0.0)
        d2sq = d2x * d2x + d2y * d2y
        d_out_sq = np.minimum(np.minimum(d1sq, d2sq), 0.0016)
        diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
        diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
        d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), 0.0009)
        return float(1.2 * np.mean(d_out_sq) + 0.8 * np.mean(d_m2p_sq))

    def fit_tool(pts):
        finite = np.all(np.isfinite(pts), axis=1)
        pts = pts[finite]
        if len(pts) < 10:
            return None
        pts = keep_main_cluster(pts, 0.03)
        if len(pts) < 10:
            return None
        use_pts, tool_z = extract_top_slice(pts)
        xy = use_pts[:, :2]
        if len(xy) < 10:
            return None
        xy_coarse = voxel_ds_2d(xy, 0.01, 180)
        xy_fine = voxel_ds_2d(xy, 0.006, 400)
        model_coarse = build_model(12, 4, 4, 10)
        model_fine = build_model(18, 6, 6, 15)
        best_area = 1000000000.0
        best_theta = 0.0
        for th in np.linspace(0.0, 0.5 * math.pi, 91):
            th_f = float(th)
            ct = math.cos(th_f)
            st = math.sin(th_f)
            rx = ct * xy_coarse[:, 0] + st * xy_coarse[:, 1]
            ry = -st * xy_coarse[:, 0] + ct * xy_coarse[:, 1]
            w = float(np.percentile(rx, 99) - np.percentile(rx, 1))
            h = float(np.percentile(ry, 99) - np.percentile(ry, 1))
            area = w * h
            if area < best_area:
                best_area = area
                best_theta = th_f
        yaw_list = [float(y) for y in np.linspace(-1.35, 1.35, 55)]
        for k in range(4):
            yaw_list.append(wrap_angle(best_theta + k * 0.5 * math.pi))
        mean_x = float(np.mean(xy_coarse[:, 0]))
        mean_y = float(np.mean(xy_coarse[:, 1]))
        candidates = []
        for yw in yaw_list:
            c = math.cos(yw)
            s = math.sin(yw)
            rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
            ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
            x_lo = float(np.percentile(rx, 2))
            x_hi = float(np.percentile(rx, 98))
            y_lo = float(np.percentile(ry, 2))
            y_hi = float(np.percentile(ry, 98))
            rot_origins = [(0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375), (c * mean_x + s * mean_y - cx_loc, -s * mean_x + c * mean_y - cy_loc), (x_hi - 0.2, y_lo + 0.025), (x_hi - 0.2, y_hi - 0.1), (x_lo, y_lo + 0.025)]
            best_sc_y = 1000000000.0
            best_cx_y = mean_x
            best_cy_y = mean_y
            for ox_r, oy_r in rot_origins:
                tx = c * ox_r - s * oy_r
                ty = s * ox_r + c * oy_r
                cx, cy = origin_to_centroid(tx, ty, yw)
                sc = score_pose(cx, cy, yw, xy_coarse, model_coarse)
                if sc < best_sc_y:
                    best_sc_y = sc
                    best_cx_y = cx
                    best_cy_y = cy
            candidates.append((best_sc_y, best_cx_y, best_cy_y, yw))
        candidates.sort(key=lambda item: item[0])
        seeds = []
        for sc_c, cx_c, cy_c, yw_c in candidates:
            too_close = False
            for prev in seeds:
                if abs(wrap_angle(yw_c - prev[2])) < 0.2:
                    too_close = True
                    break
            if not too_close:
                seeds.append((cx_c, cy_c, yw_c))
            if len(seeds) >= 3:
                break
        best_final = 1000000000.0
        best_cx = mean_x
        best_cy = mean_y
        best_yaw = 0.0
        for s_cx, s_cy, s_yaw in seeds:
            cur_cx = s_cx
            cur_cy = s_cy
            cur_yaw = s_yaw
            cur_sc = score_pose(cur_cx, cur_cy, cur_yaw, xy_fine, model_fine)
            step_xy = 0.01
            step_yaw = 0.06
            for round_idx in range(7):
                improved = True
                tries = 0
                while improved and tries < 4:
                    improved = False
                    tries += 1
                    b_cx = cur_cx
                    b_cy = cur_cy
                    b_yaw = cur_yaw
                    for dyaw in (-step_yaw, 0.0, step_yaw):
                        if dyaw == 0.0:
                            continue
                        sc = score_pose(cur_cx, cur_cy, cur_yaw + dyaw, xy_fine, model_fine)
                        if sc < cur_sc:
                            cur_sc = sc
                            b_yaw = cur_yaw + dyaw
                            improved = True
                    cur_yaw = b_yaw
                    for dx in (-step_xy, 0.0, step_xy):
                        for dy in (-step_xy, 0.0, step_xy):
                            if dx == 0.0 and dy == 0.0:
                                continue
                            sc = score_pose(cur_cx + dx, cur_cy + dy, cur_yaw, xy_fine, model_fine)
                            if sc < cur_sc:
                                cur_sc = sc
                                b_cx = cur_cx + dx
                                b_cy = cur_cy + dy
                                improved = True
                    cur_cx = b_cx
                    cur_cy = b_cy
                step_xy *= 0.5
                step_yaw *= 0.5
            if cur_sc < best_final:
                best_final = cur_sc
                best_cx = cur_cx
                best_cy = cur_cy
                best_yaw = cur_yaw
        final_yaw = wrap_angle(best_yaw)
        tx, ty = centroid_to_origin(best_cx, best_cy, final_yaw)
        return (np.array([tx, ty, tool_z], dtype=float), final_yaw)
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)
        ctx['cube_yaw'] = float(cube_res[1])
    tool_xyz = None
    tool_yaw = None
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3 and (len(pts) >= 10):
            fit = fit_tool(pts[:, :3])
            if fit is not None:
                tool_xyz, tool_yaw = fit
    if tool_xyz is None:
        red_res = robot.find_color('red')
        if red_res is not None:
            r_xyz = np.array(red_res[0], dtype=float)
            r_yaw = wrap_angle(float(red_res[1]))
            ox, oy = centroid_to_origin(float(r_xyz[0]), float(r_xyz[1]), r_yaw)
            tool_xyz = np.array([ox, oy, 0.025], dtype=float)
            tool_yaw = r_yaw
    ctx['tool_xyz'] = tool_xyz
    ctx['tool_yaw'] = float(tool_yaw) if tool_yaw is not None else 0.0
    ctx['base_xy'] = np.array([-0.615, 0.0], dtype=float)
    ctx['grasp_x_local'] = 0.04

def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])
    gx_local = float(ctx.get('grasp_x_local', 0.04))
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    gx = float(tool_xyz[0]) + c * gx_local
    gy = float(tool_xyz[1]) + s * gx_local
    z_grasp = float(tool_xyz[2]) + 0.002
    z_hover = z_grasp + 0.12
    robot.open()
    grip_offset = 0.0
    grip_yaw = tool_yaw
    if not robot.move([gx, gy, z_hover], grip_yaw):
        grip_offset = math.pi
        grip_yaw = norm_angle(tool_yaw + math.pi)
        robot.move([gx, gy, z_hover], grip_yaw)
    if not robot.move([gx, gy, z_grasp], grip_yaw):
        robot.move([gx, gy, z_grasp + 0.005], grip_yaw)
    robot.close()
    robot.move([gx, gy, z_hover], grip_yaw)
    ctx['z_grasp'] = z_grasp
    ctx['grip_yaw_offset'] = grip_offset
    ctx['grasp_x_local'] = gx_local

def execute_hook(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    gx_local = float(ctx.get('grasp_x_local', 0.04))
    z_grasp = float(ctx.get('z_grasp', 0.027))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))
    vec = cube_xy - base_xy
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))
    z_hook = z_grasp + 0.008
    hover_levels = [z_grasp + 0.1, z_grasp + 0.075]
    delta_candidates = [0.08, 0.0, 0.16, 0.24, -0.08, 0.35, -0.15]
    pocket_candidates = [(0.112, 0.0625), (0.116, 0.0625), (0.12, 0.0625), (0.124, 0.0625), (0.112, 0.058)]
    for lx_c, ly_c in pocket_candidates:
        rx_off = lx_c - gx_local
        ry_off = ly_c
        for delta in delta_candidates:
            phi = norm_angle(phi_radial + delta)
            yaw_cmd = norm_angle(phi + grip_offset)
            c = math.cos(phi)
            s = math.sin(phi)
            tcp_x = float(cube_xy[0]) - (c * rx_off - s * ry_off)
            tcp_y = float(cube_xy[1]) - (s * rx_off + c * ry_off)
            for z_hover in hover_levels:
                if robot.move([tcp_x, tcp_y, z_hover], yaw_cmd):
                    if robot.move([tcp_x, tcp_y, z_hook], yaw_cmd):
                        ctx['hook_tcp_xy'] = np.array([tcp_x, tcp_y], dtype=float)
                        ctx['hook_phi'] = phi
                        ctx['hook_yaw_cmd'] = yaw_cmd
                        ctx['hook_z'] = z_hook
                        ctx['hook_lx_c'] = lx_c
                        return True
    return False

def hook(robot, ctx):
    execute_hook(robot, ctx)

def execute_pull(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    tcp_start = np.asarray(ctx['hook_tcp_xy'], dtype=float)
    phi = float(ctx['hook_phi'])
    yaw_cmd = float(ctx['hook_yaw_cmd'])
    z_hook = float(ctx['hook_z'])
    lx_c = float(ctx.get('hook_lx_c', 0.112))
    to_base = base_xy - cube_xy
    dist = float(np.linalg.norm(to_base))
    if dist < 1e-06:
        return
    u_radial = to_base / dist
    c = math.cos(phi)
    s = math.sin(phi)
    u_loc_y = -s * float(u_radial[0]) + c * float(u_radial[1])
    if u_loc_y >= 0.0:
        u_pull = u_radial
    else:
        u_pull = np.array([-c, -s], dtype=float)
    cos_rad = max(0.5, float(np.dot(u_pull, u_radial)))
    gap = max(0.0, 0.15 - lx_c - 0.02)
    r_target = 0.44
    pull_dist = max(0.0, (dist - r_target) / cos_rad + gap)
    pull_dist = min(pull_dist, 0.55)
    n_steps = max(1, int(math.ceil(pull_dist / 0.04)))
    last_xy = tcp_start.copy()
    for step_idx in range(1, n_steps + 1):
        frac = float(step_idx) / n_steps
        p_xy = tcp_start + u_pull * (pull_dist * frac)
        if float(np.linalg.norm(p_xy - base_xy)) < 0.28:
            break
        if robot.move([float(p_xy[0]), float(p_xy[1]), z_hook], yaw_cmd):
            last_xy = p_xy
        else:
            break
    robot.move([float(last_xy[0]), float(last_xy[1]), z_hook + 0.09], yaw_cmd)

def pull(robot, ctx):
    if 'hook_tcp_xy' not in ctx:
        return
    execute_pull(robot, ctx)
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    check = robot.find_color('blue')
    if check is not None:
        new_cube = np.array(check[0], dtype=float)
        if float(np.linalg.norm(new_cube[:2] - base_xy)) >= 0.56:
            ctx['cube_xyz'] = new_cube
            if execute_hook(robot, ctx):
                execute_pull(robot, ctx)