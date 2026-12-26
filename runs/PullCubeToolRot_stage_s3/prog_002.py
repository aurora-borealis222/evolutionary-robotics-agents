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
    base_xy = np.array([-0.615, 0.0], dtype=float)
    ctx['base_xy'] = base_xy
    ctx['grasp_x_local'] = 0.04
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)
        ctx['cube_yaw'] = float(cube_res[1])
    else:
        blue_raw = robot.color_points('blue')
        if blue_raw is not None:
            bpts = np.asarray(blue_raw, dtype=float)
            if bpts.ndim == 2 and bpts.shape[1] >= 3 and (len(bpts) >= 5):
                bpts = bpts[:, :3]
                bpts = bpts[np.all(np.isfinite(bpts), axis=1)]
                if len(bpts) >= 5:
                    bmed = np.median(bpts[:, :2], axis=0)
                    bpts = bpts[np.linalg.norm(bpts[:, :2] - bmed, axis=1) < 0.08]
                    if len(bpts) >= 3:
                        bz_top = float(np.percentile(bpts[:, 2], 90))
                        ctx['cube_xyz'] = np.array([float(np.median(bpts[:, 0])), float(np.median(bpts[:, 1])), bz_top - 0.02], dtype=float)
                        ctx['cube_yaw'] = 0.0
    cx_loc = 0.12045454545454545
    cy_loc = 0.017045454545454544

    def make_uni_model(nx_s, ny_s, nx_h, ny_h):
        dxs = 0.15 / nx_s
        dys = 0.05 / ny_s
        xs = np.linspace(0.5 * dxs, 0.15 - 0.5 * dxs, nx_s)
        ys = np.linspace(-0.025 + 0.5 * dys, 0.025 - 0.5 * dys, ny_s)
        gx, gy = np.meshgrid(xs, ys)
        shaft = np.column_stack((gx.ravel(), gy.ravel()))
        dxh = 0.05 / nx_h
        dyh = 0.125 / ny_h
        xh = np.linspace(0.15 + 0.5 * dxh, 0.2 - 0.5 * dxh, nx_h)
        yh = np.linspace(-0.025 + 0.5 * dyh, 0.1 - 0.5 * dyh, ny_h)
        hx, hy = np.meshgrid(xh, yh)
        head = np.column_stack((hx.ravel(), hy.ravel()))
        return np.vstack((shaft, head))

    def eval_pose(cx, cy, yaw, xy_ds, model_xy, cap_sq):
        c = math.cos(yaw)
        s = math.sin(yaw)
        tx = cx - (c * cx_loc - s * cy_loc)
        ty = cy - (s * cx_loc + c * cy_loc)
        dx = xy_ds[:, 0] - tx
        dy = xy_ds[:, 1] - ty
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap_sq)
        diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
        diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
        d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap_sq)
        return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))

    def refine_pose(cx, cy, yaw, xy_ds, model_xy, cap_sq, step_xy, step_yaw, n_rounds):
        best_cx = cx
        best_cy = cy
        best_yaw = yaw
        best_sc = eval_pose(best_cx, best_cy, best_yaw, xy_ds, model_xy, cap_sq)
        moves = [(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (1.0, 1.0, 0.0), (1.0, -1.0, 0.0), (-1.0, 1.0, 0.0), (-1.0, -1.0, 0.0)]
        for rnd in range(n_rounds):
            improved = True
            tries = 0
            while improved and tries < 5:
                improved = False
                tries += 1
                cur_cx = best_cx
                cur_cy = best_cy
                cur_yaw = best_yaw
                for mx, my, mw in moves:
                    ncx = cur_cx + mx * step_xy
                    ncy = cur_cy + my * step_xy
                    nyw = cur_yaw + mw * step_yaw
                    sc = eval_pose(ncx, ncy, nyw, xy_ds, model_xy, cap_sq)
                    if sc < best_sc:
                        best_sc = sc
                        best_cx = ncx
                        best_cy = ncy
                        best_yaw = nyw
                        improved = True
            step_xy *= 0.5
            step_yaw *= 0.5
        return (best_sc, best_cx, best_cy, norm_angle(best_yaw))

    def extract_main_cluster(pts_in):
        if len(pts_in) < 15:
            return pts_in
        cell_c = 0.025
        cmin_x = float(np.min(pts_in[:, 0]))
        cmin_y = float(np.min(pts_in[:, 1]))
        cix = np.floor((pts_in[:, 0] - cmin_x) / cell_c).astype(np.int64)
        ciy = np.floor((pts_in[:, 1] - cmin_y) / cell_c).astype(np.int64)
        cstride = int(np.max(ciy)) + 10
        ckeys = cix * cstride + ciy
        cuniq, ccnt = np.unique(ckeys, return_counts=True)
        cell_counts = {}
        for idx in range(len(cuniq)):
            kv = int(cuniq[idx])
            cell_counts[kv // cstride, kv % cstride] = int(ccnt[idx])
        visited = set()
        best_comp = None
        best_total = -1
        for start in cell_counts:
            if start in visited:
                continue
            queue = [start]
            visited.add(start)
            comp = []
            total = 0
            q_head = 0
            while q_head < len(queue):
                ux, uy = queue[q_head]
                q_head += 1
                comp.append((ux, uy))
                total += cell_counts[ux, uy]
                for dx_c in (-1, 0, 1):
                    for dy_c in (-1, 0, 1):
                        if dx_c == 0 and dy_c == 0:
                            continue
                        nb = (ux + dx_c, uy + dy_c)
                        if nb in cell_counts and nb not in visited:
                            visited.add(nb)
                            queue.append(nb)
            if total > best_total:
                best_total = total
                best_comp = comp
        if best_comp is None or best_total < 10:
            return pts_in
        comp_keys = np.array([ux * cstride + uy for ux, uy in best_comp], dtype=np.int64)
        mask = np.isin(ckeys, comp_keys)
        return pts_in[mask]
    tool_xyz = None
    tool_yaw = None
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3 and (len(pts) >= 10):
            pts = pts[:, :3]
            pts = pts[np.all(np.isfinite(pts), axis=1)]
            if len(pts) >= 10:
                pts = extract_main_cluster(pts)
            if len(pts) >= 10:
                z_vals = pts[:, 2]
                z_lo, z_hi = np.percentile(z_vals, [2, 98])
                if float(z_hi - z_lo) < 0.008:
                    z_top = float(np.median(z_vals))
                    use_pts = pts
                else:
                    q_upper = float(np.percentile(z_vals, 90))
                    cand_z = z_vals[(z_vals >= q_upper - 0.02) & (z_vals <= float(z_hi) + 0.005)]
                    if len(cand_z) >= 10:
                        span_c = float(np.max(cand_z)) - float(np.min(cand_z))
                        n_bins = max(4, int(math.ceil(span_c / 0.003)))
                        hist, edges = np.histogram(cand_z, bins=n_bins)
                        best_bin = 0
                        best_cnt = -1
                        for bi in range(len(hist)):
                            cb = int(hist[bi])
                            if cb >= best_cnt:
                                best_cnt = cb
                                best_bin = bi
                        z_peak = 0.5 * (float(edges[best_bin]) + float(edges[best_bin + 1]))
                        peak_pts = z_vals[np.abs(z_vals - z_peak) <= 0.006]
                        z_top = float(np.median(peak_pts)) if len(peak_pts) >= 5 else z_peak
                    else:
                        z_top = float(np.percentile(z_vals, 95))
                    top_pts = pts[(z_vals >= z_top - 0.012) & (z_vals <= z_top + 0.01)]
                    if len(top_pts) >= 20:
                        use_pts = top_pts
                    else:
                        wider = pts[(z_vals >= z_top - 0.025) & (z_vals <= z_top + 0.015)]
                        use_pts = wider if len(wider) >= 10 else pts
                tool_z = z_top - 0.025
                xy = use_pts[:, :2]
                xy_coarse = voxel_downsample_2d(xy, 0.01)
                xy_med = voxel_downsample_2d(xy, 0.007)
                xy_fine = voxel_downsample_2d(xy, 0.0045)
                model_coarse = make_uni_model(12, 4, 4, 10)
                model_med = make_uni_model(15, 5, 5, 12)
                model_fine = make_uni_model(21, 7, 7, 18)
                cx_mean = float(np.mean(xy_coarse[:, 0]))
                cy_mean = float(np.mean(xy_coarse[:, 1]))
                cap_coarse = 0.05 * 0.05
                cap_fine = 0.03 * 0.03
                angle_results = []
                for yaw_val in np.linspace(-math.pi, math.pi, 90, endpoint=False):
                    yw = float(yaw_val)
                    c = math.cos(yw)
                    s = math.sin(yw)
                    rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
                    ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
                    x_lo = float(np.percentile(rx, 1))
                    x_hi = float(np.percentile(rx, 99))
                    y_lo = float(np.percentile(ry, 1))
                    y_hi = float(np.percentile(ry, 99))
                    cands = [(c * (0.5 * (x_lo + x_hi) - 0.1 + cx_loc) - s * (0.5 * (y_lo + y_hi) - 0.0375 + cy_loc), s * (0.5 * (x_lo + x_hi) - 0.1 + cx_loc) + c * (0.5 * (y_lo + y_hi) - 0.0375 + cy_loc)), (c * (x_hi - 0.2 + cx_loc) - s * (y_hi - 0.1 + cy_loc), s * (x_hi - 0.2 + cx_loc) + c * (y_hi - 0.1 + cy_loc)), (c * (x_lo + cx_loc) - s * (y_lo + 0.025 + cy_loc), s * (x_lo + cx_loc) + c * (y_lo + 0.025 + cy_loc)), (cx_mean, cy_mean)]
                    best_a_sc = 1000000000.0
                    best_a_cx = cx_mean
                    best_a_cy = cy_mean
                    for ccx, ccy in cands:
                        sc = eval_pose(ccx, ccy, yw, xy_coarse, model_coarse, cap_coarse)
                        if sc < best_a_sc:
                            best_a_sc = sc
                            best_a_cx = ccx
                            best_a_cy = ccy
                    angle_results.append((best_a_sc, best_a_cx, best_a_cy, yw))
                angle_results.sort(key=lambda item: item[0])
                peaks = []
                for item in angle_results:
                    if len(peaks) >= 5:
                        break
                    too_close = False
                    for prev in peaks:
                        if abs(norm_angle(item[3] - prev[3])) < 0.3:
                            too_close = True
                            break
                    if not too_close:
                        peaks.append(item)
                has_in_range = any((abs(item[3]) <= 1.25 for item in peaks))
                if not has_in_range:
                    for item in angle_results:
                        if abs(item[3]) <= 1.25:
                            peaks.append(item)
                            break
                med_refined = []
                for sc0, cx0, cy0, yw0 in peaks:
                    med_refined.append(refine_pose(cx0, cy0, yw0, xy_med, model_med, cap_fine, 0.01, 0.06, 4))
                med_refined.sort(key=lambda item: item[0])
                fine_candidates = med_refined[:2]
                best_in_med = None
                for item in med_refined:
                    if abs(item[3]) <= 1.25:
                        best_in_med = item
                        break
                if best_in_med is not None and all((abs(norm_angle(best_in_med[3] - fc[3])) > 0.2 for fc in fine_candidates)):
                    fine_candidates.append(best_in_med)
                final_refined = []
                for sc0, cx0, cy0, yw0 in fine_candidates:
                    final_refined.append(refine_pose(cx0, cy0, yw0, xy_fine, model_fine, cap_fine, 0.005, 0.03, 7))
                final_refined.sort(key=lambda item: item[0])
                chosen = final_refined[0]
                if abs(chosen[3]) > 1.25:
                    for item in final_refined[1:]:
                        if abs(item[3]) <= 1.25 and item[0] <= chosen[0] * 1.05:
                            chosen = item
                            break
                best_cx = chosen[1]
                best_cy = chosen[2]
                best_yaw = norm_angle(chosen[3])
                c = math.cos(best_yaw)
                s = math.sin(best_yaw)
                best_tx = best_cx - (c * cx_loc - s * cy_loc)
                best_ty = best_cy - (s * cx_loc + c * cy_loc)
                tool_xyz = np.array([best_tx, best_ty, tool_z], dtype=float)
                tool_yaw = best_yaw
    if tool_xyz is None:
        red_res = robot.find_color('red')
        if red_res is not None:
            r_xyz = np.array(red_res[0], dtype=float)
            r_yaw = norm_angle(float(red_res[1]))
            c = math.cos(r_yaw)
            s = math.sin(r_yaw)
            ox = float(r_xyz[0]) - (c * cx_loc - s * cy_loc)
            oy = float(r_xyz[1]) - (s * cx_loc + c * cy_loc)
            tool_xyz = np.array([ox, oy, 0.025], dtype=float)
            tool_yaw = r_yaw
    ctx['tool_xyz'] = tool_xyz
    ctx['tool_yaw'] = float(tool_yaw) if tool_yaw is not None else 0.0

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