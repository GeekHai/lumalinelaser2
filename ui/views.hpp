#pragma once
#include <LumaSensor.hpp>
#include <QIcon>
#include <QImage>
#include <QPointF>
#include <QQuaternion>
#include <QVector3D>
#include <QWidget>
#include <memory>

namespace luma {
QIcon icon(QString name, QString color = "#126f68", int size = 18);

class CameraView final : public QWidget {
public:
    using QWidget::QWidget;
    void setFrame(const StereoFrame &frame, bool right);
    std::uint64_t paintedFrames() const { return paintCount; }
protected:
    void paintEvent(QPaintEvent *) override;
private:
    QImage image;
    std::uint64_t sequence = 0, paintCount = 0, paintedSequence = 0;
};

/*
带独立后台渲染线程的可交互三维点云视图：
- 后台渲染线程异步完成 3D 旋转投影、深度着色与坐标轴光栅化，生成 QImage 后投递回 UI 线程绘制，不阻塞相机预览。
- 支持左键围绕光标选点旋转、右键/中键平移、滚轮向光标缩放、双击或按钮复位视角。
*/
class CloudView final : public QWidget {
public:
    explicit CloudView(QWidget *parent = nullptr);
    ~CloudView() override;
    void setCloud(Cloud points, bool ready);
    void resetView();

protected:
    void paintEvent(QPaintEvent *) override;
    void resizeEvent(QResizeEvent *) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;

private:
    struct RenderWorker;
    void updateGeometry();
    double viewScale() const;
    QVector3D pivotAt(const QPoint &pos) const;
    void scheduleRender();

    std::shared_ptr<const Cloud> cloud_;
    QImage rendered_;
    std::unique_ptr<RenderWorker> worker_;
    bool ready_ = false;
    bool rotating_ = false;
    bool panning_ = false;
    double zoom_ = 1.0;
    QQuaternion rotation_;
    QPointF pan_;
    QPoint lastMouse_;
    QVector3D center_;
    QVector3D pivot_;
    double radius_ = 1.0;
};
}
