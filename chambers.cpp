// The simulator owns free flight and normal response. Only the tangential
// velocity is modified by the game after an impulse-confirmed impact.
#include <box2d/box2d.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
constexpr float dt = 1.f/120;
constexpr int capacity = 32;

struct Table {
    b2WorldId w;
    b2ShapeDef shape = b2DefaultShapeDef();
    Table() {
        auto def = b2DefaultWorldDef();
        def.enableSleep = false;
        def.gravity = {0,0};
        def.restitutionThreshold = 0;
        def.hitEventThreshold = .01f;
        w = b2CreateWorld(&def);
        shape.material.friction = 0;
        shape.material.restitution = 1;
        shape.enableHitEvents = true;
    }
    ~Table() { b2DestroyWorld(w); }
    void wall(float y, b2Rot rotation) {
        auto def = b2DefaultBodyDef();
        def.position = {0,y};
        def.rotation = rotation;
        auto body = b2CreateBody(w,&def);
        auto box = b2MakeBox(10,.1f);
        b2CreatePolygonShape(body,&shape,&box);
    }
    b2BodyId puck(b2Vec2 pos, b2Vec2 vel) {
        auto def = b2DefaultBodyDef();
        def.type = b2_dynamicBody;
        def.enableSleep = false;
        def.motionLocks.angularZ = true;
        def.position = pos;
        def.linearVelocity = vel;
        auto body = b2CreateBody(w,&def);
        b2Circle circle{};
        circle.radius = .1f;
        b2CreateCircleShape(body,&shape,&circle);
        return body;
    }
    // Return elapsed full steps to the next recorded hit, or a negative error.
    int hit(b2BodyId body, b2Vec2 &before, b2Vec2 &after) {
        for(int step=1; step<=120; ++step) {
            before = b2Body_GetLinearVelocity(body);
            b2World_Step(w,dt,2);
            const auto events = b2World_GetContactEvents(w);
            if(events.hitCount == 0) continue;
            if(events.hitCount != 1) return -2;
            after = b2Body_GetLinearVelocity(body);
            if(!std::isfinite(after.x) || !std::isfinite(after.y)) return -3;
            return step;
        }
        return -1;
    }
};
}

// k=0 is a pure damper. k>0 is an orthogonal scatter plus a circular delay line.
// Positive status is a one-based failed trial. diag holds maxima before any edit.
extern "C" int hs_trace(int count, int T, const float *initial, const float *c,
        const int32_t *k, float *obs, int32_t *steps, float *diag) {
    std::fill_n(diag,3,0.f);
    for(int r=0; r<count; ++r) {
        if(k[r]<0 || k[r]>capacity || !(std::abs(c[r])<=1)) return -4;
        Table table;
        table.wall(.35f,{1,0});
        table.wall(-.35f,{1,0});
        const auto p = table.puck({0,0},{initial[r],3});
        float s[capacity]{};
        const float q = std::sqrt(1.f-c[r]*c[r]);
        obs[r*(T+1)] = initial[r];
        int now = 0;
        for(int i=0; i<T; ++i) {
            b2Vec2 v{},out{};
            const int elapsed = table.hit(p,v,out);
            if(elapsed<0 || v.y*out.y>=0) return r+1;
            now += elapsed;
            steps[r*T+i] = now;
            diag[0] = std::max(diag[0],std::abs(v.y+out.y));
            diag[1] = std::max(diag[1],std::abs(v.x-out.x));
            float u = c[r]*v.x;
            if(k[r]>0) {
                float &slot = s[i%k[r]];
                u += q*slot;
                slot = q*v.x-c[r]*slot;
                double energy = double(u)*u;
                for(int j=0;j<k[r];++j) energy+=double(s[j])*s[j];
                diag[2] = std::max(diag[2],float(std::abs(energy-double(initial[r])*initial[r])));
            }
            b2Body_SetLinearVelocity(p,{u,out.y});
            obs[r*(T+1)+i+1] = b2Body_GetLinearVelocity(p).x;
        }
    }
    return 0;
}

// One fresh table per shot. Input and output are world velocities [N,3,M,2].
// lambda adds a shear to rail C. At lambda=0 all impacts are unedited.
extern "C" int hs_rails(int N, int M, const float *in, const float *lambda,
        float *after, int32_t *steps, float *diag) {
    constexpr b2Vec2 directions[3] = {{1,0},{.7071067812f,.7071067812f},{.894427191f,.4472135955f}};
    std::fill_n(diag,2,0.f);
    for(int r=0;r<N;++r) for(int j=0;j<3;++j) for(int shot=0;shot<M;++shot) {
        const int i = (3*r+j)*M+shot;
        const auto rot = b2MakeRotFromUnitVector(directions[j]);
        const b2Vec2 normal{-rot.s,rot.c}, tangent{rot.c,rot.s};
        Table table;
        table.wall(0,rot);
        const auto body = table.puck(b2MulSV(.35f,normal),{in[2*i],in[2*i+1]});
        b2Vec2 v{},out{};
        steps[i] = table.hit(body,v,out);
        const float vn = b2Dot(normal,v);
        if(steps[i]<0 || vn>=0 || b2Dot(normal,out)<=0) return i+1;
        diag[0] = std::max(diag[0],std::abs(vn+b2Dot(normal,out)));
        diag[1] = std::max(diag[1],std::abs(b2Dot(tangent,b2Sub(v,out))));
        if(j==2 && lambda[r]!=0)
            b2Body_SetLinearVelocity(body,b2MulAdd(out,2.5f*lambda[r]*vn,tangent));
        const b2Vec2 result = b2Body_GetLinearVelocity(body);
        after[2*i] = result.x;
        after[2*i+1] = result.y;
    }
    return 0;
}
