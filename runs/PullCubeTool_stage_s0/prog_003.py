def perceive(robot, ctx):
    pts = robot.color_points('red')
    if pts is None or len(pts) == 0:
        res_tool = robot.find_color('red')
        if res_tool is not None:
            ctx['tool_xyz'] = np.array(res_tool[0], dtype=float)
            ctx['tool_yaw'] = 0.0
        else:
            ctx['tool_xyz'] = None
            ctx['tool_yaw'] = 0.0
    else:
        pts = np.asarray(pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3:
            pts = pts[:, :3]
            finite = np.all(np.isfinite(pts), axis=1)
            pts = pts[finite]
        else:
            pts = np.zeros((0, 3), dtype=float)
        if len(pts) < 5:
            res_tool = robot.find_color('red')
            if res_tool is not None:
                ctx['tool_xyz'] = np.array(res_tool[0], dtype=float)
                ctx['tool_yaw'] = 0.0
            else:
                ctx['tool_xyz'] = None
                ctx['tool_yaw'] = 0.0
        else:
            if len(pts) >= 20:
                xy = pts[:, :2]
                r_lo = np.percentile(xy, 1, axis=0) - 0.01
                r_hi = np.percentile(xy, 99, axis=0) + 0.01
                if r_hi[0] - r_lo[0] > 0.28 or r_hi[1] - r_lo[1] > 0.2:
                    nx_c = min(60, max(1, int(math.ceil((r_hi[0] - r_lo[0]) / 0.05))))
                    ny_c = min(60, max(1, int(math.ceil((r_hi[1] - r_lo[1]) / 0.05))))
                    h2, ex, ey = np.histogram2d(xy[:, 0], xy[:, 1], bins=(nx_c, ny_c), range=[[float(r_lo[0]), float(r_hi[0])], [float(r_lo[1]), float(r_hi[1])]])
                    hs = h2.copy()
                    if nx_c >= 3:
                        hs[1:, :] += h2[:-1, :]
                        hs[:-1, :] += h2[1:, :]
                    hs2 = hs.copy()
                    if ny_c >= 3:
                        hs2[:, 1:] += hs[:, :-1]
                        hs2[:, :-1] += hs[:, 1:]
                    pbi, pbj = np.unravel_index(int(np.argmax(hs2)), hs2.shape)
                    cx0 = 0.5 * (float(ex[pbi]) + float(ex[pbi + 1]))
                    cy0 = 0.5 * (float(ey[pbj]) + float(ey[pbj + 1]))
                    keep = (np.abs(xy[:, 0] - cx0) < 0.24) & (np.abs(xy[:, 1] - cy0) < 0.24)
                    if int(np.sum(keep)) >= 10:
                        pts = pts[keep]
            z = pts[:, 2]
            z_lo = float(np.percentile(z, 0.5))
            z_hi = float(np.percentile(z, 99.5))
            if z_hi - z_lo > 0.004 and len(pts) >= 20:
                nbins = max(4, min(120, int(math.ceil((z_hi - z_lo) / 0.002))))
                hist, edges = np.histogram(z, bins=nbins, range=(z_lo, z_hi))
                hf = hist.astype(float)
                if len(hf) >= 3:
                    sh = 0.5 * hf
                    sh[1:] += 0.25 * hf[:-1]
                    sh[:-1] += 0.25 * hf[1:]
                    sh[0] += 0.25 * hf[0]
                    sh[-1] += 0.25 * hf[-1]
                else:
                    sh = hf
                max_sh = float(np.max(sh))
                if max_sh >= 10.0:
                    thresh = max(3.0, 0.15 * max_sh)
                else:
                    thresh = max(1.0, 0.25 * max_sh)
                good_bins = np.where(sh >= thresh)[0]
                if len(good_bins) > 0:
                    k = int(good_bins[-1])
                    while k > 0 and sh[k - 1] >= sh[k]:
                        k -= 1
                    z_peak = 0.5 * (float(edges[k]) + float(edges[k + 1]))
                else:
                    z_peak = float(np.percentile(z, 97))
            else:
                z_peak = float(np.median(z))
            top = pts[np.abs(z - z_peak) <= 0.006]
            if len(top) < 15:
                top = pts[np.abs(z - z_peak) <= 0.01]
            if len(top) < 15:
                z_top_p = float(np.percentile(z, 98))
                top = pts[z >= z_top_p - 0.015]
            if len(top) < 10:
                top = pts
            top_tight = pts[np.abs(z - z_peak) <= 0.005]
            if len(top_tight) >= 10:
                tool_z = float(np.median(top_tight[:, 2]) - 0.025)
            else:
                tool_z = float(np.median(top[:, 2]) - 0.025)
            fit_pts = top if len(top) >= 40 else pts[(z >= tool_z - 0.028) & (z <= tool_z + 0.033)]
            if len(fit_pts) < 10:
                fit_pts = top
            x_min = float(np.percentile(fit_pts[:, 0], 0.5))
            x_max = float(np.percentile(fit_pts[:, 0], 99.5))
            y_min = float(np.percentile(fit_pts[:, 1], 0.5))
            y_max = float(np.percentile(fit_pts[:, 1], 99.5))
            span_x = x_max - x_min
            span_y = y_max - y_min
            if span_x <= 0.3 and span_y <= 0.25:
                res = 0.001
            elif span_x <= 0.6 and span_y <= 0.5:
                res = 0.0025
            else:
                res = 0.005
            w1 = int(round(0.15 / res))
            w2 = int(round(0.05 / res))
            h_neg = int(round(0.025 / res))
            h_handle_pos = int(round(0.025 / res))
            h_hook_pos = int(round(0.1 / res))
            w_tot = w1 + w2
            h_tot = h_neg + h_hook_pos
            h_span = h_neg + h_handle_pos
            pad = 0.035
            x0 = x_min - pad
            y0 = y_min - pad
            nx = int(math.ceil((x_max + pad - x0) / res)) + 1
            ny = int(math.ceil((y_max + pad - y0) / res)) + 1
            if nx < w_tot + 6:
                x0 -= 0.5 * (w_tot + 6 - nx) * res
                nx = w_tot + 6
            if ny < h_tot + 6:
                y0 -= 0.5 * (h_tot + 6 - ny) * res
                ny = h_tot + 6
            ix = np.floor((fit_pts[:, 0] - x0) / res).astype(int)
            iy = np.floor((fit_pts[:, 1] - y0) / res).astype(int)
            valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            cnt = np.zeros((nx, ny), dtype=np.int32)
            np.add.at(cnt, (ix[valid], iy[valid]), 1)
            sat = np.zeros((nx + 1, ny + 1), dtype=np.int32)
            sat[1:, 1:] = np.cumsum(np.cumsum(cnt, axis=0), axis=1)
            ni = nx - w_tot
            nj = ny - h_tot
            s1 = sat[w1:w1 + ni, h_span:h_span + nj] - sat[0:ni, h_span:h_span + nj] - sat[w1:w1 + ni, 0:nj] + sat[0:ni, 0:nj]
            s2 = sat[w_tot:w_tot + ni, h_tot:h_tot + nj] - sat[w1:w1 + ni, h_tot:h_tot + nj] - sat[w_tot:w_tot + ni, 0:nj] + sat[w1:w1 + ni, 0:nj]
            score = s1 + s2
            best_score = int(np.max(score))
            if best_score > 0:
                bi, bj = np.where(score == best_score)
                tool_x = x0 + float(np.mean(bi)) * res
                tool_y = y0 + (float(np.mean(bj)) + h_neg) * res
            else:
                tool_x = 0.5 * (x_min + (x_max - 0.2))
                handle = fit_pts[fit_pts[:, 0] < tool_x + 0.14]
                if len(handle) >= 10:
                    hy_min = float(np.percentile(handle[:, 1], 1.0))
                    hy_max = float(np.percentile(handle[:, 1], 99.0))
                    tool_y = 0.5 * (hy_min + hy_max)
                else:
                    tool_y = 0.5 * (y_min + 0.025 + (y_max - 0.1))
            ctx['tool_xyz'] = np.array([tool_x, tool_y, tool_z], dtype=float)
            ctx['tool_yaw'] = 0.0
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        cube_xyz, cube_yaw = cube_res
        ctx['cube_xyz'] = np.array(cube_xyz, dtype=float)
        ctx['cube_yaw'] = float(cube_yaw)
    else:
        ctx['cube_xyz'] = None
        ctx['cube_yaw'] = 0.0

def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tx, ty, tz = (float(tool_xyz[0]), float(tool_xyz[1]), float(tool_xyz[2]))
    grasp_dx = 0.03
    grasp_y = ty
    grasp_z = tz
    lift_z = tz + 0.1
    robot.open()
    for dx in (0.03, 0.04, 0.05):
        cand_x = tx + dx
        if robot.move([cand_x, grasp_y, lift_z], 0.0):
            if robot.move([cand_x, grasp_y, grasp_z], 0.0):
                grasp_dx = dx
                break
            robot.move([cand_x, grasp_y, lift_z], 0.0)
    robot.close()
    robot.move([tx + grasp_dx, grasp_y, lift_z], 0.0)
    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.2 - grasp_dx
    ctx['hook_dy'] = 0.058
    ctx['down_z'] = tz + 0.008

def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    cx, cy = (float(cube_xyz[0]), float(cube_xyz[1]))
    hook_dx_inner = ctx['hook_dx_inner']
    hook_dy = ctx['hook_dy']
    lift_z = ctx['lift_z']
    down_z = ctx['down_z']
    tz = float(ctx['tool_xyz'][2])
    hook_y = cy - hook_dy
    hook_x = None
    chosen_lift_z = lift_z
    for margin in (0.025, 0.018, 0.012, 0.006, 0.002):
        cand_x = cx + 0.02 + margin - hook_dx_inner
        ok_lift = False
        for lz in (lift_z, tz + 0.08, tz + 0.065):
            if robot.move([cand_x, hook_y, lz], 0.0):
                chosen_lift_z = lz
                ok_lift = True
                break
        if ok_lift:
            if robot.move([cand_x, hook_y, down_z], 0.0):
                hook_x = cand_x
                break
            robot.move([cand_x, hook_y, chosen_lift_z], 0.0)
    if hook_x is None:
        hook_x = cx + 0.02 + 0.015 - hook_dx_inner
        robot.move([hook_x, hook_y, down_z], 0.0)
    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['lift_z'] = chosen_lift_z

def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    hook_x = ctx['hook_x']
    hook_y = ctx['hook_y']
    down_z = ctx['down_z']
    lift_z = ctx['lift_z']
    hook_dy = ctx['hook_dy']
    for attempt in range(2):
        cube_y = hook_y + hook_dy
        desired_dist = 0.42
        dy_base = abs(cube_y - base_y)
        if dy_base < desired_dist:
            target_cx = base_x + math.sqrt(desired_dist * desired_dist - dy_base * dy_base)
        else:
            target_cx = base_x + 0.15
        target_cx = max(target_cx, -0.35)
        target_x = target_cx + 0.02 - hook_dx_inner
        if target_x > hook_x:
            target_x = hook_x
        dist_x = hook_x - target_x
        steps = max(1, int(math.ceil(dist_x / 0.05)))
        curr_x = hook_x
        for i in range(1, steps + 1):
            nx = hook_x + (target_x - hook_x) * (i / float(steps))
            if robot.move([nx, hook_y, down_z], 0.0):
                curr_x = nx
        robot.move([curr_x, hook_y, lift_z], 0.0)
        robot.move([curr_x, hook_y - 0.1, lift_z], 0.0)
        res = robot.find_color('blue')
        if res is None:
            break
        new_cube_xyz = res[0]
        ncx, ncy = (float(new_cube_xyz[0]), float(new_cube_xyz[1]))
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == 1:
            break
        hook_y = ncy - hook_dy
        for margin in (0.025, 0.015, 0.008):
            cand_x = ncx + 0.02 + margin - hook_dx_inner
            if robot.move([cand_x, hook_y, lift_z], 0.0) and robot.move([cand_x, hook_y, down_z], 0.0):
                hook_x = cand_x
                break
        else:
            break